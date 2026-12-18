@echo off
rem Use this instead of start.bat if swiping RIGHT shows "<< SEEK BACK" in the camera window
rem (your webcam already mirrors the picture).
call "%~dp0start.bat" --camera-mirrored %*
