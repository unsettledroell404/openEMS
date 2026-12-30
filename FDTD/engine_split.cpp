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
#include "tools/mpi_ranks.h"

#include <condition_variable>
#include <exception>
#include <iomanip>
#include <mutex>
#include <stdexcept>
#include <thread>

using std::cout;
using std::endl;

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
	//! With several timesteps between two exchanges: the first and the last lines it owns, with their state
	std::vector<FDTD_FLOAT> firstLines, lastLines;
	double times[COPY+1] = {0, 0};   //!< in seconds, see Time
	Worker worker;

	unsigned int Local(unsigned int x) const {return x-slab.first;}
};

Engine_Split::Engine_Split(const Operator* op) : Engine(op)
{
	m_type = UNKNOWN;   // its fields are those of its engines: read through GetVolt() and GetCurr() only
}

Engine_Split* Engine_Split::New(const Operator* op, const std::vector<Engine_Slab>& slabs, unsigned int steps, bool timing, const std::function<void(size_t n)>& prepare)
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
		if (part->slab.rank!=g_mpi.Rank())
			continue;
		if (e->m_First==NULL)
			e->m_First = part;
		e->m_Last = part;
		part->worker.Start([part, n, &prepare]()
		{
			prepare(n);
			part->eng.reset(part->slab.op->CreateEngine());
		});
		if (std::exception_ptr error = part->worker.Wait())
			std::rethrow_exception(error);
	}
	if (e->m_First==NULL)
		throw std::logic_error("Engine_Split::New: no slab for this rank");
	if (g_mpi.Enabled() && (g_mpi.Rank()==0))
		for (std::unique_ptr<Line[]>& lines : e->m_Lines)
			lines.reset(new Line[e->numLines[0]]);
	if ((steps>1) && (e->m_Parts.size()>1))
	{
		if (e->PrepareLines(steps))
			e->m_Steps = steps;
		else
			cout << "Engine_Split: an exchange every timestep, the engines or the materials at the cuts do not allow more" << endl;
	}
	e->m_Timing = timing;
	return e.release();
}

Engine_Split::~Engine_Split()
{
	// the other ranks follow once rank 0 is set up
	if (m_Lines[0])
		Tell(QUIT);
	if (m_Timing && (g_mpi.Rank()==0))
		ReportTimes();
	// each on its thread, as it was created
	RunAll([](Part& part) {part.eng.reset();});
}

void Engine_Split::RunAll(const std::function<void(Part&)>& fn) const
{
	for (const std::unique_ptr<Part>& part : m_Parts)
	{
		Part* p = part.get();
		if (!p->eng)
			continue;   // of another rank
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
	Clock::time_point t = Clock::now();
	if (part.lower)
		part.eng->WriteCurrents(part.Local(part.slab.begin-1), part.lower->lastLine[last].data());
	if (part.upper)
		part.eng->WriteCurrents(part.Local(part.slab.end), part.upper->firstLine[last].data());
	AddTime(part.times[COPY], t);
	part.eng->IterateTS(1);
	AddTime(part.times[COMPUTE], t);
	if (part.lower)
		part.eng->ReadCurrents(part.Local(part.slab.begin), part.firstLine[next].data());
	if (part.upper)
		part.eng->ReadCurrents(part.Local(part.slab.end-1), part.lastLine[next].data());
	AddTime(part.times[COPY], t);
}

void Engine_Split::ExchangeRanks()
{
	if (!g_mpi.Enabled())
		return;
	const int last = numTS%2;
	Part* lower = m_First->lower;
	Part* upper = m_Last->upper;
	const int down = lower ? lower->slab.rank : -1;
	const int up = upper ? upper->slab.rank : -1;
	const size_t plane = m_First->firstLine[last].size();
	Clock::time_point t = Clock::now();
	if (m_Timing)
		g_mpi.Barrier();   // or the transfer has the wait for the slowest rank, too
	AddTime(m_Times[WAIT], t);
	g_mpi.SendReceive(m_Last->lastLine[last].data(), plane, up, lower ? lower->lastLine[last].data() : NULL, plane, down);
	g_mpi.SendReceive(m_First->firstLine[last].data(), plane, down, upper ? upper->firstLine[last].data() : NULL, plane, up);
	AddTime(m_Times[TRANSFER], t);
	++m_Exchanges;
}

bool Engine_Split::PrepareLines(unsigned int steps)
{
	// per slab the first and the last lines it owns, and those of its lower and its upper neighbour: size and layout
	enum {FIRST, LAST, LOWER, UPPER, COUNT};
	std::vector<double> info(m_Parts.size()*2*COUNT, 0);
	RunAll([&](Part& part)
	{
		size_t n = 0;
		while (m_Parts[n].get()!=&part)
			++n;
		auto prepare = [&](int which, unsigned int x)
		{
			uint64_t layout = 0;
			info[2*(n*COUNT+which)] = part.eng->PrepareLines(part.Local(x), steps, layout);
			info[2*(n*COUNT+which)+1] = layout>>16;   // exact as a double
		};
		if (part.lower)
		{
			prepare(FIRST, part.slab.begin);
			prepare(LOWER, part.slab.begin-steps);
		}
		if (part.upper)
		{
			prepare(LAST, part.slab.end-steps);
			prepare(UPPER, part.slab.end);
		}
	});
	if (g_mpi.Enabled())
	{
		g_mpi.Sum(info.data(), info.size());
		g_mpi.Broadcast(info.data(), info.size());
	}
	for (size_t n=0; n+1<m_Parts.size(); ++n)
		for (int i=0; i<2; ++i)
		{
			const double* lower = &info[2*n*COUNT];
			const double* upper = &info[2*(n+1)*COUNT];
			if ((lower[2*LAST]==0) || (upper[2*FIRST]==0) || (lower[2*LAST+i]!=upper[2*LOWER+i]) || (upper[2*FIRST+i]!=lower[2*UPPER+i]))
				return false;
		}
	for (size_t n=0; n<m_Parts.size(); ++n)
	{
		m_Parts[n]->firstLines.assign((size_t)info[2*(n*COUNT+FIRST)], 0);
		m_Parts[n]->lastLines.assign((size_t)info[2*(n*COUNT+LAST)], 0);
	}
	return true;
}

void Engine_Split::ExchangeLines()
{
	RunAll([this](Part& part)
	{
		Clock::time_point t = Clock::now();
		if (part.lower)
			part.eng->ReadLines(part.Local(part.slab.begin), m_Steps, part.firstLines.data());
		if (part.upper)
			part.eng->ReadLines(part.Local(part.slab.end-m_Steps), m_Steps, part.lastLines.data());
		AddTime(part.times[COPY], t);
	});
	if (g_mpi.Enabled())
	{
		Part* lower = m_First->lower;
		Part* upper = m_Last->upper;
		const int down = lower ? lower->slab.rank : -1;
		const int up = upper ? upper->slab.rank : -1;
		Clock::time_point t = Clock::now();
		if (m_Timing)
			g_mpi.Barrier();
		AddTime(m_Times[WAIT], t);
		g_mpi.SendReceive(m_Last->lastLines.data(), m_Last->lastLines.size(), up,
		                  lower ? lower->lastLines.data() : NULL, lower ? lower->lastLines.size() : 0, down);
		g_mpi.SendReceive(m_First->firstLines.data(), m_First->firstLines.size(), down,
		                  upper ? upper->firstLines.data() : NULL, upper ? upper->firstLines.size() : 0, up);
		AddTime(m_Times[TRANSFER], t);
		++m_Exchanges;
	}
	RunAll([this](Part& part)
	{
		Clock::time_point t = Clock::now();
		if (part.lower)
			part.eng->WriteLines(part.Local(part.slab.begin-m_Steps), m_Steps, part.lower->lastLines.data());
		if (part.upper)
			part.eng->WriteLines(part.Local(part.slab.end), m_Steps, part.upper->firstLines.data());
		AddTime(part.times[COPY], t);
	});
	m_Valid = m_Steps;
}

void Engine_Split::AddTime(double& sum, Clock::time_point& start) const
{
	if (!m_Timing)
		return;
	const Clock::time_point now = Clock::now();
	sum += std::chrono::duration<double>(now-start).count();
	start = now;
}

void Engine_Split::ReportTimes()
{
	enum {TOTAL = NUM_TIMES, EXCHANGES, STEPS, SENT, COUNT};
	std::vector<double> all((size_t)g_mpi.Size()*COUNT, 0);
	double* mine = &all[(size_t)g_mpi.Rank()*COUNT];
	// the slabs of a rank run at the same time
	size_t slabs = 0;
	for (const std::unique_ptr<Part>& part : m_Parts)
		if (part->eng)
		{
			for (int t=0; t<=COPY; ++t)
				m_Times[t] += part->times[t];
			++slabs;
		}
	for (int t=0; t<=COPY; ++t)
		m_Times[t] /= slabs;
	std::copy(m_Times, m_Times+NUM_TIMES, mine);
	if (numTS>0)
		mine[TOTAL] = std::chrono::duration<double>(Clock::now()-m_Start).count();
	mine[EXCHANGES] = m_Exchanges;
	mine[STEPS] = numTS;
	// the values of one exchange, to both neighbours
	if (m_First->lower)
		mine[SENT] += (m_Steps>1) ? m_First->firstLines.size() : m_First->firstLine[0].size();
	if (m_Last->upper)
		mine[SENT] += (m_Steps>1) ? m_Last->lastLines.size() : m_Last->lastLine[0].size();
	if (g_mpi.Enabled())
		g_mpi.Sum(all.data(), all.size());
	if (g_mpi.Rank()>0)
		return;
	const std::ios::fmtflags flags = cout.flags();
	const std::streamsize precision = cout.precision();
	cout << "Split timing, in seconds (rest: probes, energy, waiting for rank 0)" << endl;
	cout << "  rank  steps  total  compute   copy   wait  transfer   rest  exchanges  MB sent each" << endl;
	cout << std::fixed;
	for (int r=0; r<g_mpi.Size(); ++r)
	{
		const double* a = &all[(size_t)r*COUNT];
		const double rest = a[TOTAL]-a[COMPUTE]-a[COPY]-a[WAIT]-a[TRANSFER];
		cout << std::setw(6) << r << std::setprecision(0) << std::setw(7) << a[STEPS] << std::setprecision(2) << std::setw(7) << a[TOTAL]
		     << std::setw(9) << a[COMPUTE] << std::setw(7) << a[COPY] << std::setw(7) << a[WAIT] << std::setw(10) << a[TRANSFER] << std::setw(7) << rest
		     << std::setprecision(0) << std::setw(11) << a[EXCHANGES] << std::setprecision(2) << std::setw(14)
		     << (a[EXCHANGES]>0 ? a[SENT]*sizeof(FDTD_FLOAT)/1e6 : 0.0) << endl;
	}
	cout.flags(flags);
	cout.precision(precision);
}

void Engine_Split::Iterate(unsigned int iterTS)
{
	if (m_Timing && (numTS==0))
		m_Start = Clock::now();
	while ((m_Steps>1) && (iterTS>0))
	{
		const unsigned int steps = std::min(iterTS, m_Steps);
		if (m_Valid<steps)
			ExchangeLines();
		RunAll([this, steps](Part& part)
		{
			Clock::time_point t = Clock::now();
			part.eng->IterateTS(steps);
			AddTime(part.times[COMPUTE], t);
		});
		numTS += steps;
		m_Valid -= steps;
		iterTS -= steps;
	}
	for (unsigned int n=0; n<iterTS; ++n)
	{
		RunAll([this](Part& part) {Step(part);});
		++numTS;
		ExchangeRanks();
	}
}

bool Engine_Split::IterateTS(unsigned int iterTS)
{
	Tell(ITERATE, iterTS);
	ForgetLines();
	Iterate(iterTS);
	return true;
}

void Engine_Split::NextInterval(float curr_speed)
{
	Tell(NEXT_INTERVAL, curr_speed);
	RunAll([curr_speed](Part& part) {part.eng->NextInterval(curr_speed);});
}

void Engine_Split::UpdateHostMirror()
{
	RunAll([](Part& part) {part.eng->UpdateHostMirror();});
}

void Engine_Split::Tell(Command cmd, double a, double b, double c, double d, double e, double f) const
{
	if (!g_mpi.Enabled())
		return;
	double msg[7] = {(double)cmd, a, b, c, d, e, f};
	g_mpi.Broadcast(msg, 7);
}

void Engine_Split::Serve()
{
	while (true)
	{
		double msg[7];
		g_mpi.Broadcast(msg, 7);
		switch ((Command)(int)msg[0])
		{
		case ITERATE:
			Iterate((unsigned int)msg[1]);
			break;
		case NEXT_INTERVAL:
			RunAll([&msg](Part& part) {part.eng->NextInterval(msg[1]);});
			break;
		case READ_LINE:
			SendLine(msg[1]!=0, (unsigned int)msg[2]);
			break;
		case SET_VALUE:
			SetValue(msg[1]!=0, (unsigned int)msg[2], (unsigned int)msg[3], (unsigned int)msg[4], (unsigned int)msg[5], msg[6]);
			break;
		case ENERGY:
		{
			const unsigned int numNodes[3] = {(unsigned int)msg[1], (unsigned int)msg[2], (unsigned int)msg[3]};
			std::vector<double> sums(2*m_Parts.size());
			CalcEnergy(numNodes, sums.data());
			break;
		}
		case QUIT:
			if (m_Timing)
				ReportTimes();
			return;
		}
	}
}

void Engine_Split::SendLine(bool curr, unsigned int x) const
{
	const Part* part = m_Owner[x];
	if (!part->eng)
		return;
	std::vector<FDTD_FLOAT> data(3*(size_t)numLines[1]*numLines[2]);
	const unsigned int local = part->Local(x);
	size_t i = 0;
	for (unsigned int n=0; n<3; ++n)
		for (unsigned int y=0; y<numLines[1]; ++y)
			for (unsigned int z=0; z<numLines[2]; ++z)
				data[i++] = curr ? part->eng->GetCurr(n, local, y, z) : part->eng->GetVolt(n, local, y, z);
	g_mpi.Send(data.data(), data.size(), 0);
}

FDTD_FLOAT Engine_Split::ReadRemote(bool curr, unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	Line& line = m_Lines[curr ? 1 : 0][x];
	if (!line.valid.load(std::memory_order_acquire))
	{
		// the threads of a dump read at the same time
		std::lock_guard<std::mutex> lock(m_LineMutex);
		if (!line.valid.load(std::memory_order_relaxed))
		{
			Tell(READ_LINE, curr, x);
			line.data.resize(3*(size_t)numLines[1]*numLines[2]);
			g_mpi.Receive(line.data.data(), line.data.size(), m_Owner[x]->slab.rank);
			line.valid.store(true, std::memory_order_release);
		}
	}
	return line.data[LineIndex(n, y, z)];
}

void Engine_Split::ForgetLines()
{
	for (std::unique_ptr<Line[]>& lines : m_Lines)
		if (lines)
			for (unsigned int x=0; x<numLines[0]; ++x)
				lines[x].valid = false;
}

FDTD_FLOAT Engine_Split::GetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	const Part* part = m_Owner[x];
	return part->eng ? part->eng->GetVolt(n, part->Local(x), y, z) : ReadRemote(false, n, x, y, z);
}

FDTD_FLOAT Engine_Split::GetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const
{
	const Part* part = m_Owner[x];
	return part->eng ? part->eng->GetCurr(n, part->Local(x), y, z) : ReadRemote(true, n, x, y, z);
}

void Engine_Split::SetValue(bool curr, unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	m_Valid = 0;
	Part* part = m_Owner[x];
	if (part->eng && curr)
		part->eng->SetCurr(n, part->Local(x), y, z, value);
	else if (part->eng)
		part->eng->SetVolt(n, part->Local(x), y, z, value);
	else if (m_Lines[0])
		m_Lines[curr ? 1 : 0][x].valid = false;
}

void Engine_Split::SetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	Tell(SET_VALUE, false, n, x, y, z, value);
	SetValue(false, n, x, y, z, value);
}

void Engine_Split::SetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value)
{
	Tell(SET_VALUE, true, n, x, y, z, value);
	SetValue(true, n, x, y, z, value);
}

//! The energy sums (E, H) of every slab, on rank 0
void Engine_Split::CalcEnergy(const unsigned int numNodes[3], double* sums) const
{
	RunAll([&](Part& part)
	{
		size_t n = 0;
		while (m_Parts[n].get()!=&part)
			++n;
		double& E = sums[2*n];
		double& H = sums[2*n+1];
		// the lines it owns: all up to the last one, without those before the first
		const unsigned int first = part.Local(part.slab.begin);
		unsigned int nodes[3] = {part.Local(std::min(part.slab.end, numNodes[0])), numNodes[1], numNodes[2]};
		if (part.eng->CalcFastEnergy(nodes, E, H))
		{
			double E0 = 0, H0 = 0;
			nodes[0] = first;
			if ((first>0) && part.eng->CalcFastEnergy(nodes, E0, H0))
			{
				E -= E0;
				H -= H0;
			}
			return;
		}
		// the engine leaves it to Engine_Interface_FDTD
		E = H = 0;
		for (unsigned int x=first; x<nodes[0]; ++x)
			for (unsigned int y=0; y<nodes[1]; ++y)
				for (unsigned int z=0; z<nodes[2]; ++z)
					for (unsigned int c=0; c<3; ++c)
					{
						const FDTD_FLOAT volt = part.eng->GetVolt(c, x, y, z);
						const FDTD_FLOAT curr = part.eng->GetCurr(c, x, y, z);
						E += volt*volt;
						H += curr*curr;
					}
	});
	if (g_mpi.Enabled())
		g_mpi.Sum(sums, 2*m_Parts.size());
}

bool Engine_Split::CalcFastEnergy(const unsigned int numNodes[3], double& E_energy, double& H_energy) const
{
	Tell(ENERGY, numNodes[0], numNodes[1], numNodes[2]);
	std::vector<double> sums(2*m_Parts.size());
	CalcEnergy(numNodes, sums.data());
	E_energy = H_energy = 0;
	for (size_t n=0; n<m_Parts.size(); ++n)
	{
		E_energy += sums[2*n];
		H_energy += sums[2*n+1];
	}
	return true;
}
