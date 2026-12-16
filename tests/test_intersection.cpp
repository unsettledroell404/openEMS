// SPDX-License-Identifier: GPL-3.0-or-later
#include "tools/useful.h"
#include <cmath>
#include <iostream>

int main()
{
	const double p0[] = {1,2,3}, p1[] = {3,2,3}, p2[] = {2,4,3};
	auto check = [&](double x, double z, int code, double t)
	{
		const double start[] = {x,3,2}, end[] = {x+1,3,z};
		double point[3], dist;
		int result = LinePlaneIntersection(p0,p1,p2,start,end,point,dist);
		auto close = [](double a, double b) { return std::fabs(a-b)<1e-12; };
		bool ok = result==code && close(dist,t);
		if (code==-1)
			ok = ok && close(point[0],0) && close(point[1],0) && close(point[2],0);
		else
			ok = ok && close(point[0],x+t) && close(point[1],3) && close(point[2],3);
		if (!ok)
			std::cerr << "Expected intersection code " << code << " and t=" << t
			          << ", got " << result << " and t=" << dist << std::endl;
		return ok;
	};
	return check(2,6,0,0.25) && check(4,6,1,0.25) &&
	       check(1,2.5,2,2) && check(2,2,-1,0) ? 0 : 1;
}
