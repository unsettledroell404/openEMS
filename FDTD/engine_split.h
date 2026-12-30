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

#ifndef ENGINE_SPLIT_H
#define ENGINE_SPLIT_H

#include "engine.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

//! A slab of the mesh, see Engine_Split
struct Engine_Slab
{
	std::shared_ptr<Operator> op;   //!< built, with a mesh of its own (Operator_Slab); NULL if another rank runs it
	int rank;                       //!< the MPI rank that runs it, 0 without MPI
	unsigned int first;             //!< the line of the whole mesh that is the first of the slab
	unsigned int begin, end;        //!< the lines of the whole mesh the slab owns
};

//! Several engines, each with a slab of consecutive x lines, that run as one
/*!
  Any engine can run a slab: it is an engine of its own on the operator of its slab
  (Operator_Slab), stepped one timestep at a time. It knows nothing of the split.

  A slab owns the lines [begin, end) and has a few more (Margin) of its neighbours. Between
  two timesteps it gets the tangential currents of the lines begin-1 and end, from the
  neighbours that own them. That is all it needs:
  - the voltages of the lines it owns read the currents of the lines begin-1 to end-1;
  - its currents of the line end-1 read the voltages of the line end. Those it computes
    itself, from the currents of the lines end-1 and end. So they are right in every
    timestep, and with them what the extensions keep for them (PML, dispersive materials).
  The other values of the lines of the neighbours are wrong and never used. The lines beyond
  begin-1 and end only make the materials of those two lines the same as in the whole mesh.

  With \a steps timesteps between two exchanges (temporal blocking needs several at a time)
  a slab gets the \a steps lines next to its own on each side, with the state of their
  materials (Engine::ReadLines()). In every timestep one more of them is wrong, from the
  outside; the slab computes them, too, until the next exchange.

  Each slab has a thread, which creates its engine and runs it: a GPU engine belongs to the
  device its thread has selected.

  With MPI (g_mpi) each rank runs some consecutive slabs, and the ranks exchange the planes
  between them. Rank 0 has the simulation: the other ranks follow it (Serve()). It reads their
  fields with GetVolt() and GetCurr() as those of its own slabs, so that nothing that reads
  the fields has to know of MPI.
  */
class Engine_Split : public Engine
{
public:
	//! The lines a slab has on each side beyond those it owns, for \a steps timesteps between two exchanges
	static unsigned int Margin(unsigned int steps) {return steps+2;}

	//! \a prepare(n) runs on the thread of slab n right before its engine is created
	/*!
	  \a steps timesteps between two exchanges, for slabs with Margin(steps); one if the engines
	  cannot copy the lines, or two neighbours do not have the same state in them.
	  \a timing: measure and print where the time goes, see ReportTimes().
	  */
	static Engine_Split* New(const Operator* op, const std::vector<Engine_Slab>& slabs, unsigned int steps, bool timing, const std::function<void(size_t n)>& prepare);
	virtual ~Engine_Split();

	virtual bool IterateTS(unsigned int iterTS);
	virtual void NextInterval(float curr_speed);

	virtual FDTD_FLOAT GetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const;
	virtual FDTD_FLOAT GetVolt(unsigned int n, const unsigned int pos[3]) const {return GetVolt(n, pos[0], pos[1], pos[2]);}
	virtual FDTD_FLOAT GetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z) const;
	virtual FDTD_FLOAT GetCurr(unsigned int n, const unsigned int pos[3]) const {return GetCurr(n, pos[0], pos[1], pos[2]);}
	virtual void SetVolt(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value);
	virtual void SetVolt(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value) {SetVolt(n, pos[0], pos[1], pos[2], value);}
	virtual void SetCurr(unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value);
	virtual void SetCurr(unsigned int n, const unsigned int pos[3], FDTD_FLOAT value) {SetCurr(n, pos[0], pos[1], pos[2], value);}

	virtual void UpdateHostMirror();
	virtual bool CalcFastEnergy(const unsigned int numNodes[3], double& E_energy, double& H_energy) const;

	//! Of the ranks but the first: do what rank 0 does, until it deletes its engine
	void Serve();

protected:
	Engine_Split(const Operator* op);

	class Worker;
	struct Part;
	std::vector<std::unique_ptr<Part>> m_Parts;
	std::vector<Part*> m_Owner;   //!< by x line

	//! Run \a fn for every slab on its thread, and wait for all
	void RunAll(const std::function<void(Part&)>& fn) const;
	void Step(Part& part);
	void Iterate(unsigned int iterTS);

	//! What the time of a rank goes to; the first two are measured by slab
	enum Time {COMPUTE, COPY, WAIT, TRANSFER, NUM_TIMES};
	typedef std::chrono::steady_clock Clock;
	bool m_Timing = false;
	double m_Times[NUM_TIMES] = {0, 0, 0, 0};   //!< in seconds
	size_t m_Exchanges = 0;                     //!< between the ranks
	Clock::time_point m_Start;                  //!< of the first timestep
	//! Add the time since \a start to \a sum, and set \a start to now
	void AddTime(double& sum, Clock::time_point& start) const;
	//! Rank 0 prints the times of all ranks, which all have to call it
	void ReportTimes();

	unsigned int m_Steps = 1;   //!< the most timesteps between two exchanges
	unsigned int m_Valid = 0;   //!< the timesteps left until the next one, with m_Steps>1
	//! Whether all slabs can run \a steps timesteps between two exchanges; sizes the buffers
	bool PrepareLines(unsigned int steps);
	void ExchangeLines();

	Part* m_First = NULL;   //!< of the slabs of this rank
	Part* m_Last = NULL;
	//! The planes between the slabs of this rank and those of its neighbours
	void ExchangeRanks();

	enum Command {ITERATE, NEXT_INTERVAL, READ_LINE, SET_VALUE, ENERGY, QUIT};
	//! Rank 0: have the other ranks do it, too
	void Tell(Command cmd, double a=0, double b=0, double c=0, double d=0, double e=0, double f=0) const;
	void CalcEnergy(const unsigned int numNodes[3], double* sums) const;
	void SetValue(bool curr, unsigned int n, unsigned int x, unsigned int y, unsigned int z, FDTD_FLOAT value);
	void SendLine(bool curr, unsigned int x) const;

	//! Rank 0: a line of another rank, from its first read until the next timestep
	struct Line
	{
		std::vector<FDTD_FLOAT> data;
		std::atomic<bool> valid;
		Line() : valid(false) {}
	};
	mutable std::unique_ptr<Line[]> m_Lines[2];   //!< voltages and currents, by x line
	mutable std::mutex m_LineMutex;
	size_t LineIndex(unsigned int n, unsigned int y, unsigned int z) const {return ((size_t)n*numLines[1]+y)*numLines[2]+z;}
	FDTD_FLOAT ReadRemote(bool curr, unsigned int n, unsigned int x, unsigned int y, unsigned int z) const;
	void ForgetLines();
};

#endif // ENGINE_SPLIT_H
