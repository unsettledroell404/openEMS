/*
*	Copyright (C) 2026 the openEMS contributors
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "engine_split.h"
#include "tools/denormal.h"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

//! A thread that runs one job after the other
class Engine_Split::Worker
{
public:
	Worker() : m_Thread([this]() {Loop();}) {}
	~Worker()
	{
		Start(nullptr);
		m_Thread.join();
	}
	//! Start \a job, an empty one ends the thread
	void Start(std::function<void()> job)
	{
		{
			std::lock_guard<std::mutex> lock(m_Mutex);
			m_Job = std::move(job);
			m_Busy = true;
		}
		m_Changed.notify_all();
	}
	//! Wait for the job, returns what it threw
	std::exception_ptr Wait()
	{
		std::unique_lock<std::mutex> lock(m_Mutex);
		m_Changed.wait(lock, [this]() {return !m_Busy;});
		std::exception_ptr error = m_Error;
		m_Error = nullptr;
		return error;
	}

protected:
	void Loop()
	{
		// as the thread that runs the simulation; the threads an engine starts from here inherit it
		Denormal::FlushToZero flushToZero;
		std::unique_lock<std::mutex> lock(m_Mutex);
		while (true)
		{
			m_Changed.wait(lock, [this]() {return m_Busy;});
			if (!m_Job)
				return;
			lock.unlock();
			std::exception_ptr error;
			try {m_Job();}
			catch (...) {error = std::current_exception();}
			lock.lock();
			m_Error = error;
			m_Busy = false;
			m_Changed.notify_all();
		}
	}

	std::mutex m_Mutex;
	std::condition_variable m_Changed;
	std::function<void()> m_Job;
	std::exception_ptr m_Error;
	bool m_Busy = false;
	std::thread m_Thread;   // the last member: it uses the others
};

struct Engine_Split::Part
{
	Engine_Slab slab;
	std::unique_ptr<Engine> eng;
	Part* lower = NULL;
	Part* upper = NULL;
	//! The currents of the first and the last line it owns, after an even and an odd timestep: the
	//! neighbours read those of the last timestep while this one writes the next
	std::vector<FDTD_FLOAT> firstLine[2], lastLine[2];
	Worker worker;

	unsigned int Local(unsigned int x) const {return x-slab.first;}
};

Engine_Split::Engine_Split(const Operator* op) : Engine(op)
{
	m_type = UNKNOWN;   // its fields are those of its engines: read through GetVolt() and GetCurr() only
}

Engine_Split* Engine_Split::New(const Operator* op, const std::vector<Engine_Slab>& slabs, const std::function<void(size_t n)>& prepare)
{
	std::unique_ptr<Engine_Split> e(new Engine_Split(op));
	const size_t plane = 2*(size_t)e->numLines[1]*e->numLines[2];
	for (const Engine_Slab& slab : slabs)
	{
		std::unique_ptr<Part> part(new Part);
		part->slab = slab;
		for (int n=0; n<2; ++n)
		{
			part->firstLine[n].assign(plane, 0);
			part->lastLine[n].assign(plane, 0);
		}
		if (!e->m_Parts.empty())
		{
			part->lower = e->m_Parts.back().get();
			part->lower->upper = part.get();
		}
		for (unsigned int x=slab.begin; x<slab.end; ++x)
			e->m_Owner.push_back(part.get());
		e->m_Parts.push_back(std::move(part));
	}
	if (e->m_Owner.size()!=e->numLines[0])
		throw std::logic_error("Engine_Split::New: the slabs do not cover the mesh");
	// one after the other: the setup of an engine is not made for several at a time
	for (size_t n=0; n<e->m_Parts.size(); ++n)
	{
		Part* part = e->m_Parts[n].get();
		part->worker.Start([part, n, &prepare]()
		{
			prepare(n);
			part->eng.reset(part->slab.op->CreateEngine());
		});
		if (std::exception_ptr error = part->worker.Wait())
			std::rethrow_exception(error);
	}
	return e.release();
}

Engine_Split::~Engine_Split()
{
	// each on its thread, as it was created
	RunAll([](Part& part) {part.eng.reset();});
}

void Engine_Split::RunAll(const std::function<void(Part&)>& fn) const
{
	for (const std::unique_ptr<Part>& part : m_Parts)
	{
		Part* p = part.get();
		p->worker.Start([p, &fn]() {fn(*p);});
	}
	std::exception_ptr error;
	for (const std::unique_ptr<Part>& part : m_Parts)
		if (std::exception_ptr e = part->worker.Wait())
			error = e;
	if (error)
		std::rethrow_exception(error);
}

void Engine_Split::Step(Part& part)
{
	const int last = numTS%2, next = 1-last;
	if (part.lower)
		part.eng->WriteCurrents(part.Local(part.slab.begin-1), part.lower->lastLine[last].data());
	if (part.upper)
		part.eng->WriteCurrents(part.Local(part.slab.end), part.upper->firstLine[last].data());
	part.eng->IterateTS(1);
	if (part.lower)
		part.eng->ReadCurrents(part.Local(part.slab.begin), part.firstLine[next].data());
	if (part.upper)
		part.eng->ReadCurrents(part.Local(part.slab.end-1), part.lastLine[next].data());
}

bool Engine_Split::IterateTS(unsigned int iterTS)
{
	for (unsigned int n=0; n<iterTS; ++n)
	{
		RunAll([this](Part& part) {Step(part);});
		++numTS;
	}
	return true;
}

void Engine_Split::NextInterval(float curr_speed)
{
	RunAll([curr_speed](Part& part) {part.eng->NextInterval(curr_speed);});
}

void Engine_Split::UpdateHostMirror()
{
	RunAll([](Part& part) {part.eng->UpdateHostMirror();});
}

FDTD_FLOAT Engine_Split::GetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	const Part* part = m_Owner[x];
	return part->eng->GetVolt(n, part->Local(x), y, z);
}

FDTD_FLOAT Engine_Split::GetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	const Part* part = m_Owner[x];
	return part->eng->GetCurr(n, part->Local(x), y, z);
}

void Engine_Split::SetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	Part* part = m_Owner[x];
	part->eng->SetVolt(n, part->Local(x), y, z, value);
}

void Engine_Split::SetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	Part* part = m_Owner[x];
	part->eng->SetCurr(n, part->Local(x), y, z, value);
}

bool Engine_Split::CalcFastEnergy(const unsigned int numNodes[3], double& E_energy, double& H_energy) const
{
	struct Sum {bool ok; double E, H;};
	std::vector<Sum> sums(m_Parts.size());
	RunAll([&](Part& part)
	{
		// the lines it owns: all up to the last one, without those before the first
		size_t n = 0;
		while (m_Parts[n].get()!=&part)
			++n;
		Sum& sum = sums[n];
		unsigned int nodes[3] = {part.Local(std::min(part.slab.end, numNodes[0])), numNodes[1], numNodes[2]};
		sum.E = sum.H = 0;
		sum.ok = part.eng->CalcFastEnergy(nodes, sum.E, sum.H);
		nodes[0] = part.Local(part.slab.begin);
		if (sum.ok && (nodes[0]>0))
		{
			double E = 0, H = 0;
			sum.ok = part.eng->CalcFastEnergy(nodes, E, H);
			sum.E -= E;
			sum.H -= H;
		}
	});
	E_energy = H_energy = 0;
	for (const Sum& sum : sums)
	{
		if (!sum.ok)
			return false;
		E_energy += sum.E;
		H_energy += sum.H;
	}
	return true;
}
