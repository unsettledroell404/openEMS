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

#include "mpi_ranks.h"

#include <climits>
#include <stdexcept>

#ifdef MPI_SUPPORT
// the C API only: the C++ bindings are gone since MPI-3
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

static int Count(size_t count)
{
	if (count>INT_MAX)
		throw std::runtime_error("MPI: a plane of the mesh is too large for one message");
	return (int)count;
}
#endif

MPI_Ranks g_mpi;

#ifdef MPI_SUPPORT

void MPI_Ranks::Init(int* argc, char*** argv)
{
	// a dump reads the fields of the other ranks from a thread of its own, while the main thread waits for it
	int provided = 0;
	MPI_Init_thread(argc, argv, MPI_THREAD_SERIALIZED, &provided);
	m_Initialized = true;
	MPI_Comm_rank(MPI_COMM_WORLD, &m_Rank);
	MPI_Comm_size(MPI_COMM_WORLD, &m_Size);
	if ((provided<MPI_THREAD_SERIALIZED) && (m_Size>1))
		throw std::runtime_error("the MPI library does not provide MPI_THREAD_SERIALIZED");
}

void MPI_Ranks::Finalize()
{
	if (m_Initialized)
		MPI_Finalize();
	m_Initialized = false;
}

void MPI_Ranks::Abort(int code)
{
	if (m_Initialized)
		MPI_Abort(MPI_COMM_WORLD, code);
}

void MPI_Ranks::Broadcast(double* data, int count) const
{
	MPI_Bcast(data, count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

void MPI_Ranks::Sum(double* data, int count) const
{
	MPI_Reduce((m_Rank==0) ? MPI_IN_PLACE : data, data, count, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
}

void MPI_Ranks::Barrier() const
{
	MPI_Barrier(MPI_COMM_WORLD);
}

void MPI_Ranks::Send(const float* data, size_t count, int to) const
{
	MPI_Send(data, Count(count), MPI_FLOAT, to, 0, MPI_COMM_WORLD);
}

void MPI_Ranks::Receive(float* data, size_t count, int from) const
{
	MPI_Recv(data, Count(count), MPI_FLOAT, from, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

void MPI_Ranks::SendReceive(const float* send, size_t sendCount, int to, float* recv, size_t recvCount, int from) const
{
	MPI_Sendrecv(send, (to<0) ? 0 : Count(sendCount), MPI_FLOAT, (to<0) ? MPI_PROC_NULL : to, 1,
				 recv, (from<0) ? 0 : Count(recvCount), MPI_FLOAT, (from<0) ? MPI_PROC_NULL : from, 1,
				 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

#else

void MPI_Ranks::Init(int*, char***) {}
void MPI_Ranks::Finalize() {}
void MPI_Ranks::Abort(int) {}
void MPI_Ranks::Broadcast(double*, int) const {}
void MPI_Ranks::Sum(double*, int) const {}
void MPI_Ranks::Barrier() const {}
void MPI_Ranks::Send(const float*, size_t, int) const {}
void MPI_Ranks::Receive(float*, size_t, int) const {}
void MPI_Ranks::SendReceive(const float*, size_t, int, float*, size_t, int) const {}

#endif
