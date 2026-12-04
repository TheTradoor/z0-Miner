@echo off
rem z0 miner: put your z0 address after ADDRESS=, save, then double-click this file.
set ADDRESS=

if "%ADDRESS%"=="" (
  echo Open mine.bat in Notepad and put your z0 address after ADDRESS=
  pause
  exit /b 1
)
"%~dp0z0-miner.exe" --address %ADDRESS%
pause
