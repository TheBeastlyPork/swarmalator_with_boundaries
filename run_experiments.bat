@echo off
rem ---------------------------------------------------------------------------
rem run_all.bat - runs every condition for the paper.
rem   6 geometries x 5 (J,K) settings = 30 conditions, 3 seeds each.
rem Put this file next to experiment.py and run it from that folder.
rem A condition whose results\...\summary.json already exists is skipped,
rem so you can stop (Ctrl+C) and restart without losing finished work.
rem ---------------------------------------------------------------------------
setlocal

rem ---- settings you may want to change -------------------------------------
set PY=python
set AGENTS=100
set TMAX=100
set SEEDS=3
set SEED0=0
set WORKERS=3
set OUT=results
rem ---------------------------------------------------------------------------

rem Geometries: "experiment size"   (size is ignored for "none")
rem (J,K) pairs: "J K"
for %%G in ("" "circle 0.25" "circle 0.5" "circle 0.75" "wall 0.25" "wall 0.5") do (
  for /f "tokens=1,2" %%a in (%%G) do (
    for %%P in ("1 0.5" "1 0" "1 -0.3" "1 -0.7" "1.5 -0.7") do (
      for /f "tokens=1,2" %%j in (%%P) do (
        call :run %%a %%b %%j %%k
      )
    )
  )
)

echo.
echo Finished at %TIME%.
if exist failed_runs.txt (
  echo Some runs failed, see failed_runs.txt
) else (
  echo All runs completed.
)
endlocal
exit /b 0

:run
set EXP=%~1
set SIZE=%~2
set JJ=%~3
set KK=%~4
set NAME=%EXP%_size%SIZE%_J%JJ%_K%KK%_N%AGENTS%_T%TMAX%
if exist "%OUT%\%NAME%\summary.json" (
  echo [skip] %NAME%
  exit /b 0
)
echo [run ] %TIME%  %NAME%
%PY% experiment.py %EXP% --size %SIZE% --J %JJ% --K %KK% --agents %AGENTS% --tmax %TMAX% --seeds %SEEDS% --seed0 %SEED0% --workers %WORKERS% --out %OUT%
if errorlevel 1 (
  echo [FAIL] %NAME%
  >> failed_runs.txt echo %NAME%
)
exit /b 0