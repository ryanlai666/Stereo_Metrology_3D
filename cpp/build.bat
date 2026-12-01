@echo off
rem Build the C++ SGM core, its GoogleTest suite and the pybind11 module on Windows without admin rights:
rem   MSVC from Visual Studio 2022 (vcvars64), CMake + Ninja + pybind11 from the project venv (.venv).
rem Usage:  cpp\build.bat [extra cmake -D options]
setlocal
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"

if "%STEREO3D_VCVARS%"=="" set "STEREO3D_VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%STEREO3D_VCVARS%" (
  echo vcvars64.bat not found - set STEREO3D_VCVARS to your Visual Studio vcvars64.bat
  exit /b 1
)
call "%STEREO3D_VCVARS%" >nul || exit /b 1
set "PATH=%ROOT%\.venv\Scripts;%PATH%"

cmake -S "%ROOT%\cpp" -B "%ROOT%\cpp\build" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DPython_EXECUTABLE="%ROOT%\.venv\Scripts\python.exe" %* || exit /b 1
cmake --build "%ROOT%\cpp\build" --parallel 4 || exit /b 1
ctest --test-dir "%ROOT%\cpp\build" --output-on-failure || exit /b 1
echo BUILD+TESTS OK
