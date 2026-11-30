@echo off
setlocal EnableExtensions
rem ====================================================================
rem  MEMORA launcher. Double-click this file: it finds CMake, builds the
rem  project the first time, and shows a menu. Nothing else to install
rem  except Visual Studio with the "Desktop development with C++" workload.
rem ====================================================================
cd /d "%~dp0"
title MEMORA

call :find_cmake
if defined CMAKE goto menu
echo.
echo   Could not find CMake.
echo   Install Visual Studio with the "Desktop development with C++" workload,
echo   then double-click MEMORA.bat again.
echo.
pause
exit /b 1

:menu
cls
echo.
echo   ======================================================
echo     MEMORA  -  context-aware memory eviction  (CAFA)
echo   ======================================================
echo.
echo     1   Build and run all tests
echo     2   Viva demo: small graph, every step shown
echo     3   Viva demo with LRU as the main policy
echo     4   Compare all 10 policies on 1,500 memories
echo     5   Sparse vs dense graph  (degree 2, then degree 12)
echo     6   Website, live on the C++ engine  (needs Python)
echo     7   Redraw the charts in figures\
echo     8   Save to GitHub  (commit and push)
echo     0   Exit
echo.
set "pick="
set /p "pick=   Type a number and press Enter: "
if "%pick%"=="1" goto opt_tests
if "%pick%"=="2" goto opt_trace
if "%pick%"=="3" goto opt_trace_lru
if "%pick%"=="4" goto opt_demo
if "%pick%"=="5" goto opt_density
if "%pick%"=="6" goto opt_web
if "%pick%"=="7" goto opt_charts
if "%pick%"=="8" goto opt_git
if "%pick%"=="0" exit /b 0
goto menu

:opt_tests
set "BUILT="
call :build
if errorlevel 1 goto done
"%TESTS%"
goto done

:opt_trace
call :build
if errorlevel 1 goto done
"%EXE%" --trace
goto done

:opt_trace_lru
call :build
if errorlevel 1 goto done
"%EXE%" --trace --policy lru
goto done

:opt_demo
call :build
if errorlevel 1 goto done
"%EXE%" --demo
goto done

:opt_density
call :build
if errorlevel 1 goto done
echo.
echo   ---- SPARSE graph, average degree 2: structure matters most ----
echo.
"%EXE%" --demo --degree 2
echo.
echo   ---- DENSE graph, average degree 12: the advantage almost vanishes ----
echo.
"%EXE%" --demo --degree 12
goto done

:opt_web
call :build
if errorlevel 1 goto done
call :find_python
if not defined PY goto web_static
cls
echo.
echo   Starting the website on the C++ engine. Your browser will open.
echo   Every graph and result on the page is computed by memora.exe.
echo.
%PY% tools\serve.py
goto done
:web_static
echo   Python was not found, so the website opens on its built-in JavaScript
echo   engine instead of the C++ one. Install Python from python.org, tick
echo   "Add python.exe to PATH", and option 6 will use the C++ engine.
start "" "%~dp0docs\index.html"
goto done

:opt_charts
call :find_python
if not defined PY goto no_python
echo   Checking matplotlib...
%PY% -m pip install --quiet --disable-pip-version-check matplotlib
%PY% tools\plot.py
goto done
:no_python
echo   Python not found. Install it from python.org and tick "Add python.exe to PATH".
goto done

:opt_git
where git >nul 2>nul
if errorlevel 1 goto no_git
git status --short
echo.
set "msg="
set /p "msg=   Commit message, or just press Enter: "
if not defined msg set "msg=Update Memora"
git add -A
git commit -m "%msg%"
git push
goto done
:no_git
echo   Git is not installed. Get it from git-scm.com.
goto done

:done
echo.
pause
goto menu

rem --------------------------------------------------------------------
rem  Build once per session (option 1 always rebuilds).
:build
if defined BUILT exit /b 0
if exist "build\CMakeCache.txt" goto build_now
echo   First run: setting up the build. This takes a minute...
if not exist build mkdir build
"%CMAKE%" -S . -B build > "build\configure_log.txt" 2>&1
if errorlevel 1 goto configure_failed
:build_now
echo   Building...
"%CMAKE%" --build build --config Release > "build\build_log.txt" 2>&1
if errorlevel 1 goto build_failed
set "EXE=build\Release\memora.exe"
if not exist "%EXE%" set "EXE=build\memora.exe"
set "TESTS=build\Release\memora_tests.exe"
if not exist "%TESTS%" set "TESTS=build\memora_tests.exe"
set "BUILT=1"
cls
exit /b 0
:configure_failed
type "build\configure_log.txt"
echo.
echo   Setup failed. The log is above.
exit /b 1
:build_failed
type "build\build_log.txt"
echo.
echo   Build failed. The errors are above.
exit /b 1

rem --------------------------------------------------------------------
rem  CMake: the one this build was configured with, else Visual Studio's
rem  bundled copy, else whatever is on PATH.
:find_cmake
set "CMAKE="
if not exist "build\CMakeCache.txt" goto find_cmake_vs
for /f "tokens=1,* delims==" %%a in ('findstr /b /c:"CMAKE_COMMAND:INTERNAL=" "build\CMakeCache.txt"') do set "CMAKE=%%b"
if not defined CMAKE goto find_cmake_vs
set "CMAKE=%CMAKE:/=\%"
if exist "%CMAKE%" exit /b 0
set "CMAKE="
:find_cmake_vs
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto find_cmake_guess
set "VSDIR="
for /f "delims=" %%i in ('call "%VSWHERE%" -latest -prerelease -products * -property installationPath') do set "VSDIR=%%i"
if not defined VSDIR goto find_cmake_guess
set "CMAKE=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if exist "%CMAKE%" exit /b 0
set "CMAKE="
:find_cmake_guess
for %%v in (18 2022 2019) do for %%e in (Community Professional Enterprise BuildTools) do if not defined CMAKE if exist "%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" set "CMAKE=%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if defined CMAKE exit /b 0
for /f "delims=" %%i in ('where cmake 2^>nul') do if not defined CMAKE set "CMAKE=%%i"
exit /b 0

:find_python
set "PY="
where py >nul 2>nul && set "PY=py"
if defined PY exit /b 0
where python >nul 2>nul && set "PY=python"
exit /b 0
