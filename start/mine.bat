@echo off
rem z0 miner: put your z0 address or pool worker ID after ADDRESS=, save, then double-click this file.
set ADDRESS=

if "%ADDRESS%"=="" goto missing
if not "%ADDRESS:~0,3%"=="z0w" goto address
echo %ADDRESS%| find "." >nul || set ADDRESS=%ADDRESS%.rig1
"%~dp0z0-miner.exe" --account %ADDRESS%
goto done

:address
"%~dp0z0-miner.exe" --address %ADDRESS%
goto done

:missing
echo Open mine.bat in Notepad and put your z0 address or pool worker ID after ADDRESS=

:done
pause
