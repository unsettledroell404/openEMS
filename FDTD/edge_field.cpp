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

#include "edge_field.h"
#include "tools/constants.h"

#include <algorithm>
#include <cmath>
#include <complex>

typedef std::complex<double> cdouble;

namespace
{
//! the upper half plane including the real axis, which the branches of the roots below are for (no negative zero)
cdouble UpperHalf(cdouble w)
{
	return cdouble(w.real(), (w.imag()>0) ? w.imag() : 0.0);
}

//! a sheet: the potential sqrt(r)*cos(theta/2) as the imaginary part
cdouble Sheet(cdouble zeta)
{
	const cdouble q = std::sqrt(zeta);
	return cdouble(-q.imag(), q.real());
}
}

bool Edge_Field::Potential(double x, double z, double t, double& phi, double& psi)
{
	const cdouble zeta(x, z);
	if (t<=0)
	{
		const cdouble w = Sheet(zeta);
		phi = w.imag();
		psi = w.real();
		return true;
	}

	// Schwarz-Christoffel: the upper half plane w onto the outside of the plate, the corners at
	// w = 1 and w = -1. The potential is the imaginary part of w. Inverted by Newton's method.
	const cdouble I(0, 1);
	auto map = [&](cdouble w) {
		const cdouble r = std::sqrt(w-1.0)*std::sqrt(w+1.0);
		return -t/PI*(w*r - std::log(w+r)) - I*t;
	};
	auto slope = [&](cdouble w) {return -2*t/PI*std::sqrt(w-1.0)*std::sqrt(w+1.0);};

	const double scale = std::abs(zeta) + t;
	const cdouble distant = Sheet(zeta + 0.5*t*I)*std::sqrt(PI/t);   // the plate from far away
	const cdouble start[] = {distant, distant+0.3*I, cdouble(0.1,0.5), cdouble(1.2,0.2), cdouble(-1.2,0.2), 1.1*distant+0.1*I, cdouble(1,0.05), cdouble(-1,0.05)};
	for (cdouble w : start)
	{
		w = cdouble(w.real(), std::max(w.imag(), 1e-6));
		for (int i=0; i<80; ++i)
		{
			const cdouble d = slope(w);
			if (std::abs(d)<1e-14*t)
			{
				w += 1e-3*I;
				continue;
			}
			const cdouble step = (map(w)-zeta)/d;
			double a = 1;
			while (((w-a*step).imag()<-1e-9) && (a>1e-3))
				a /= 2;
			w = UpperHalf(w-a*step);
			if (std::abs(step)<1e-13*(1+std::abs(w)))
				break;
		}
		if (std::abs(map(w)-zeta)<1e-9*scale)
		{
			phi = w.imag();
			psi = w.real();
			return true;
		}
	}
	return false;
}

double Edge_Field::FactorAhead(double d, double h_out, double h_in, double t)
{
	double phi, unused, psi_out, psi_in;
	if (!Potential(d, 0, t, phi, unused) || !Potential(d/2, h_out, t, unused, psi_out) || !Potential(d/2, -h_in, t, unused, psi_in))
		return 1;
	return std::abs(psi_out-psi_in)*d / (phi*(h_out+h_in));
}

double Edge_Field::FactorAbove(double d, double w_out, double w_in, double t)
{
	double phi, unused, psi_out, psi_in;
	if (!Potential(0, d, t, phi, unused) || !Potential(w_out, d/2, t, unused, psi_out) || !Potential(-w_in, d/2, t, unused, psi_in))
		return 1;
	return std::abs(psi_out-psi_in)*d / (phi*(w_out+w_in));
}
