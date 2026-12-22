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

#ifndef EDGE_FIELD_H
#define EDGE_FIELD_H

//! The static field at the edge of a metal plate, and how far off the flux of a mesh edge starting at it is
/*!
  The plate fills x<0, -t<z<0 in the cross section of the edge, seen from its upper corner
  (0,0); t=0 is a sheet. The field at the corner is singular, so the voltage along a mesh edge
  over its length times the area of the dual face is not the flux through this face. The factors
  returned are the true flux over this estimate: the permittivity of the mesh edge has to be
  multiplied with it, the permeability on the same face of the mesh divided by it (the field
  of a wave along the edge is static in the cross section, with the same velocity).

  They depend on the mesh and the thickness only, in any unit of length.
  */
namespace Edge_Field
{
//! The mesh edge from the corner to (d,0), its dual face from \a h_in below (on the side of the plate) to \a h_out above it
double FactorAhead(double d, double h_out, double h_in, double t);
//! The mesh edge from the corner to (0,d), its dual face from \a w_in over the plate to \a w_out ahead of it
double FactorAbove(double d, double w_out, double w_in, double t);
//! The potential \a phi (0 on the metal) and the stream function \a psi at (x,z) outside of the metal. Returns false if it was not found.
bool Potential(double x, double z, double t, double& phi, double& psi);
}

#endif // EDGE_FIELD_H
