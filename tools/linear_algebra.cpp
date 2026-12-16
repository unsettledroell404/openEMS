/*
*	Copyright (C) 2026 Roel Budé (roel.bude@proton.me)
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

#include "linear_algebra.h"

#include <Eigen/Cholesky>
#include <Eigen/QR>

namespace LinearAlgebra
{
bool SolveLeastSquares(const std::vector<double>& A, const std::vector<double>& b, int m,
                       const std::vector<int>& cols, std::vector<double>& z)
{
	if (m<=0 || b.size()!=std::size_t(m) || A.size()%m || cols.size()>b.size())
		return false;
	for (int col : cols)
		if (col<0 || std::size_t(col)>=A.size()/m)
			return false;
	if (cols.empty())
	{
		z.clear();
		return true;
	}

	const Eigen::Map<const Eigen::MatrixXd> matrix(A.data(), m, A.size()/m);
	Eigen::MatrixXd active(m, cols.size());
	for (std::size_t j=0; j<cols.size(); ++j)
		active.col(j) = matrix.col(cols[j]);

	const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(active);
	if (qr.rank()!=active.cols())
		return false;
	z.resize(cols.size());
	Eigen::Map<Eigen::VectorXd> solution(z.data(), z.size());
	solution = qr.solve(Eigen::Map<const Eigen::VectorXd>(b.data(), m));
	return solution.allFinite();
}

bool SolvePositiveDefinite(const std::vector<double>& M, std::vector<double>& A, std::size_t m)
{
	if (m==0 || M.size()/m!=m || M.size()%m || A.size()!=M.size())
		return false;

	using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
	const Eigen::Map<const RowMatrix> matrix(M.data(), m, m);
	const Eigen::LLT<Eigen::MatrixXd> solver(matrix);
	if (solver.info()!=Eigen::Success)
		return false;
	Eigen::Map<RowMatrix> rhs(A.data(), m, m);
	solver.solveInPlace(rhs);
	return rhs.allFinite();
}
}
