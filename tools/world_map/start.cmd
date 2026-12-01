@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "map_uv="
for %%I in (uv.exe) do set "map_uv=%%~$PATH:I"
if not defined map_uv if exist "%USERPROFILE%\.local\bin\uv.exe" set "map_uv=%USERPROFILE%\.local\bin\uv.exe"
if not defined map_uv for /d %%I in ("%APPDATA%\Python\Python*") do if exist "%%~fI\Scripts\uv.exe" set "map_uv=%%~fI\Scripts\uv.exe"
if not defined map_uv goto missing
"%map_uv%" run --locked python -u -m tools.world_map.launch --prefer-mcp %*
set "map_exit=%ERRORLEVEL%"
goto done
:missing
echo uv.exe was not found. Install uv as described in README.md.
set "map_exit=1"
:done
popd
pause
exit /b %map_exit%
