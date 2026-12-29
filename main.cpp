/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include <iostream>
#include <chrono>
#include <fstream>
#include <sstream>
#include <thread>

#include "openems.h"

#include "tools/global.h"
#include "tools/mpi_ranks.h"

#ifndef GIT_VERSION
#define GIT_VERSION "unknown:compiled@" __DATE__
#endif

using namespace std;

static int run(int argc, const char* argv[])
{
	openEMS FDTD;

	if (g_mpi.Rank()==0)
		openEMS::WelcomeScreen();

	if (argc<=1)
	{
		FDTD.showUsage();
		return -1;
	}

	try
	{
		// an unknown option or value throws
		g_settings.parseCommandLineArguments(argc, argv);

		int EC = FDTD.ParseFDTDSetup(argv[1]);
		if (!EC) {
			cerr << "openEMS - ParseFDTDSetup failed." << endl;
			return 1;
		}
		if (FDTD.SetupFDTD()!=0)
			return 0;   // --no-simulation: done
		FDTD.RunFDTD();
	}
	catch (const std::exception& e)
	{
		cerr << "openEMS: Error: " << e.what() << endl;
		return 1;
	}

	return 0;
}

int main(int argc, const char* argv[])
{
	try
	{
		g_mpi.Init(&argc, const_cast<char***>(&argv));
	}
	catch (const std::exception& e)
	{
		cerr << "openEMS: Error: " << e.what() << endl;
		g_mpi.Abort(1);
		return 1;
	}

	// the console is for rank 0, the others write a log file each
	ofstream rankLog;
	streambuf* coutBuf = cout.rdbuf();
	streambuf* cerrBuf = cerr.rdbuf();
	if (g_mpi.Rank()>0)
	{
		rankLog.open(g_mpi.RankFileName("openEMS.log").c_str());
		cout.rdbuf(rankLog.rdbuf());
		cerr.rdbuf(rankLog.rdbuf());
	}

	const int ret = run(argc, argv);

	cout.rdbuf(coutBuf);
	cerr.rdbuf(cerrBuf);
	if ((ret!=0) && g_mpi.Enabled())
	{
		// what all ranks refuse, rank 0 explains: it goes first
		if (g_mpi.Rank()>0)
		{
			this_thread::sleep_for(chrono::seconds(1));
			cerr << "openEMS: rank " << g_mpi.Rank() << " failed, see " << g_mpi.RankFileName("openEMS.log") << endl;
		}
		rankLog.close();
		g_mpi.Abort(ret);   // the others may wait for this one
	}
	g_mpi.Finalize();
	return ret;
}
