@echo off
rem Checks that the pinch gesture can change your screen brightness (no camera needed).
call "%~dp0start.bat" --test-brightness %*
