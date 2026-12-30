/*
*	Copyright (C) 2026 Ivan Iudice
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

#ifndef MPI_RANKS_H
#define MPI_RANKS_H

#include "tools/global.h"

#include <cstddef>
#include <string>

//! The processes (ranks) of an MPI run, see Engine_Split
/*!
  Without MPI_SUPPORT, or outside mpirun, there is one rank and nothing to communicate.
  */
class OPENEMS_EXPORT MPI_Ranks
{
public:
	//! Initialize MPI, call first thing in main()
	void Init(int* argc, char*** argv);
	//! Finalize MPI, call last thing in main()
	void Finalize();
	//! Terminate all ranks
	void Abort(int code);

	int Rank() const {return m_Rank;}
	int Size() const {return m_Size;}
	bool Enabled() const {return m_Size>1;}

	//! From rank 0 to all others
	void Broadcast(double* data, int count) const;
	//! The sums over all ranks, on rank 0
	void Sum(double* data, int count) const;
	//! Wait until all ranks are here
	void Barrier() const;
	void Send(const float* data, size_t count, int to) const;
	void Receive(float* data, size_t count, int from) const;
	//! Send \a send to rank \a to and receive \a recv from rank \a from (-1: none)
	void SendReceive(const float* send, size_t sendCount, int to, float* recv, size_t recvCount, int from) const;

	//! A file name with the rank of this process prepended
	std::string RankFileName(const std::string& name) const {return "rank" + std::to_string(m_Rank) + "_" + name;}

protected:
	int m_Rank = 0;
	int m_Size = 1;
	bool m_Initialized = false;
};

OPENEMS_EXPORT extern MPI_Ranks g_mpi;

#endif // MPI_RANKS_H
