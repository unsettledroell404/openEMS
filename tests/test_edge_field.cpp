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

/*
  Tests for the field at a metal edge (Edge_Field): the potential of a plate
  solves its equation and is 0 on the metal, the factors of a mesh edge match
  the closed forms of the two limits, a sheet (r^1/2) and a single 90 degree
  corner (r^2/3).

  Build with -DOPENEMS_BUILD_TESTS=ON and run it through ctest. Exits non-zero
  and prints "FAIL: ..." per failed check.
*/

#include "FDTD/edge_field.h"
#include "tools/constants.h"

#include <cmath>
#include <iostream>

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cout << "FAIL: " << msg << "\n"; ++fails; } } while (0)

// potential r^p sin(p a) and stream function around a corner, a: the angle from the upper face; p: 1/2 a sheet, 2/3 a corner
static void Corner(double x, double z, double p, double& phi, double& psi)
{
	const double r = std::hypot(x, z), a = PI - std::atan2(z, x);
	phi = std::pow(r, p)*std::sin(p*a);
	psi = std::pow(r, p)*std::cos(p*a);
}

static double Ahead(double d, double h_out, double h_in, double p)
{
	double phi, a, b, unused;
	Corner(d, 0, p, phi, unused);
	Corner(d/2, h_out, p, unused, a);
	Corner(d/2, -h_in, p, unused, b);
	return std::abs(a-b)*d/(phi*(h_out+h_in));
}

static double Above(double d, double w_out, double w_in, double p)
{
	double phi, a, b, unused;
	Corner(0, d, p, phi, unused);
	Corner(w_out, d/2, p, unused, a);
	Corner(-w_in, d/2, p, unused, b);
	return std::abs(a-b)*d/(phi*(w_out+w_in));
}

int main()
{
	using namespace Edge_Field;

	const double size[] = {0.05, 0.3, 1, 4, 20};
	for (double d : size)
		for (double w : size)
			for (double v : size)
			{
				CHECK(std::abs(FactorAhead(d, w, v, 0)/Ahead(d, w, v, 0.5)-1)<1e-12, "sheet, ahead " << d << " " << w << " " << v);
				CHECK(std::abs(FactorAbove(d, w, v, 0)/Above(d, w, v, 0.5)-1)<1e-12, "sheet, above " << d << " " << w << " " << v);
				CHECK(std::abs(FactorAhead(d, w, v, 1e-7)/FactorAhead(d, w, v, 0)-1)<1e-3, "thin plate, ahead " << d << " " << w << " " << v);
				CHECK(std::abs(FactorAbove(d, w, v, 1e-7)/FactorAbove(d, w, v, 0)-1)<1e-3, "thin plate, above " << d << " " << w << " " << v);
				CHECK(std::abs(FactorAhead(d, w, v, 1e6)/Ahead(d, w, v, 2./3)-1)<2e-3, "corner, ahead " << d << " " << w << " " << v);
				CHECK(std::abs(FactorAbove(d, w, v, 1e6)/Above(d, w, v, 2./3)-1)<2e-3, "corner, above " << d << " " << w << " " << v);
				for (double t : size)
				{
					// 1 is also what is returned if no potential was found
					CHECK(FactorAhead(d, w, v, t)!=1, "plate, ahead " << d << " " << w << " " << v << " " << t);
					CHECK(FactorAbove(d, w, v, t)!=1, "plate, above " << d << " " << w << " " << v << " " << t);
				}
			}

	// square cells: a known value of each limit
	CHECK(std::abs(FactorAhead(1, 0.5, 0.5, 0)-0.643594)<1e-5, "sheet, square cells: " << FactorAhead(1, 0.5, 0.5, 0));
	CHECK(std::abs(FactorAhead(1, 0.5, 0.5, 1e6)-0.7937)<1e-4, "corner, square cells: " << FactorAhead(1, 0.5, 0.5, 1e6));

	// the potential: positive outside of the metal, its gradient a quarter turn from that of the stream function, 0 on the metal
	const double eps = 1e-4;
	for (double t : {0.01, 1., 30.})
		for (double x=-2.9; x<3; x+=0.37)
			for (double z=-2.9; z<3; z+=0.41)
			{
				if ((x<0.01) && (z>-t-0.01) && (z<0.01))
					continue;
				double p[4], s[4], phi, psi;
				bool ok = Potential(x, z, t, phi, psi) && (phi>0);
				ok = ok && Potential(x+eps, z, t, p[0], s[0]) && Potential(x-eps, z, t, p[1], s[1]);
				ok = ok && Potential(x, z+eps, t, p[2], s[2]) && Potential(x, z-eps, t, p[3], s[3]);
				CHECK(ok, "no potential at " << x << " " << z << " t=" << t);
				if (!ok)
					continue;
				const double px=p[0]-p[1], pz=p[2]-p[3], sx=s[0]-s[1], sz=s[2]-s[3];
				CHECK(std::hypot(px+sz, pz-sx)<1e-3*std::hypot(px, pz), "not conjugate at " << x << " " << z << " t=" << t);
			}
	double phi, psi;
	CHECK(Potential(-1, 0, 1, phi, psi) && (std::abs(phi)<1e-6), "the upper face is not at 0: " << phi);
	CHECK(Potential(-1, -1, 1, phi, psi) && (std::abs(phi)<1e-6), "the lower face is not at 0: " << phi);
	CHECK(Potential(0, -0.5, 1, phi, psi) && (std::abs(phi)<1e-6), "the end is not at 0: " << phi);

	if (fails==0)
		std::cout << "all edge field tests passed\n";
	return (fails==0) ? 0 : 1;
}
