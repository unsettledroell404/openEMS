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

#ifndef OPERATOR_SLAB_H
#define OPERATOR_SLAB_H

#include "operator.h"

#include <vector>

//! The operator of the x lines [first, last] of the mesh of a whole operator, see Engine_Split
/*!
  \a Base is the class of the whole operator (Operator or Operator_Cylinder). Only the mesh
  differs: the geometry, the materials and the extensions are set up on it as on any other.
  */
template <class Base> class Operator_Slab : public Base
{
public:
	static Operator_Slab* New(const Operator* whole, unsigned int first, unsigned int last, unsigned int numThreads)
	{
		Operator_Slab* op = new Operator_Slab();
		op->m_Whole = whole;
		op->m_First = first;
		op->m_Last = last;
		op->SetNumThreads(numThreads);
		op->Init();
		return op;
	}

	virtual const Operator* GetWholeOperator(unsigned int& firstLine) const
	{
		firstLine = m_First;
		return m_Whole;
	}

protected:
	virtual void SetupCSXGrid(CSRectGrid* grid)
	{
		unsigned int num = 0;
		double* lines = grid->GetLines(0, NULL, num, true);
		const std::vector<double> all(lines, lines+num);
		delete[] lines;
		grid->ClearLines(0);
		for (unsigned int i=m_First; (i<=m_Last) && (i<num); ++i)
			grid->AddDiscLine(0, all[i]);
		Base::SetupCSXGrid(grid);
	}

	const Operator* m_Whole = NULL;
	unsigned int m_First = 0;
	unsigned int m_Last = 0;
};

#endif // OPERATOR_SLAB_H
