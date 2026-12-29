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

#include <functional>
#include <memory>
#include <vector>

//! A slab of the mesh, see Engine_Split
struct Engine_Slab
{
	std::shared_ptr<Operator> op;   //!< built, with a mesh of its own (Operator_Slab)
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

  Each slab has a thread, which creates its engine and runs it: a GPU engine belongs to the
  device its thread has selected.
  */
class Engine_Split : public Engine
{
public:
	//! The lines a slab has on each side beyond those it owns
	static constexpr unsigned int Margin = 3;

	//! \a prepare(n) runs on the thread of slab n right before its engine is created
	static Engine_Split* New(const Operator* op, const std::vector<Engine_Slab>& slabs, const std::function<void(size_t n)>& prepare);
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

protected:
	Engine_Split(const Operator* op);

	class Worker;
	struct Part;
	std::vector<std::unique_ptr<Part>> m_Parts;
	std::vector<Part*> m_Owner;   //!< by x line

	//! Run \a fn for every slab on its thread, and wait for all
	void RunAll(const std::function<void(Part&)>& fn) const;
	void Step(Part& part);
};

#endif // ENGINE_SPLIT_H
