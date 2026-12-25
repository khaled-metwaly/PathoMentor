@echo off
REM Train both arms x seeds 0-4 of one student at one FOV, one process per run, then run the statistics.
REM usage: scripts\run_all_seeds.bat <fov> <data_root> <teacher_cache.npy> [out_dir] [student]
REM student = name of a file in configs\students (default deeplabv3plus)
setlocal
set FOV=%~1
set DATA=%~2
set TEACHER=%~3
set OUT=%~4
set STUDENT=%~5
if "%OUT%"=="" set OUT=runs
if "%STUDENT%"=="" set STUDENT=deeplabv3plus
if "%TEACHER%"=="" (echo usage: run_all_seeds.bat ^<fov^> ^<data_root^> ^<teacher_cache.npy^> [out_dir] [student] & exit /b 1)
for %%S in (0 1 2 3 4) do (
  if not exist "%OUT%\%STUDENT%_baseline_fov%FOV%_seed%%S\%STUDENT%_baseline_fov%FOV%_seed%%S_results.json" python -m pathomentor.train --config configs\students\%STUDENT%.yaml --run-name %STUDENT%_baseline_fov%FOV%_seed%%S --arm baseline --fov %FOV% --seed %%S --data-root "%DATA%" --out-dir "%OUT%" || exit /b 1
  if not exist "%OUT%\%STUDENT%_mentor_fov%FOV%_seed%%S\%STUDENT%_mentor_fov%FOV%_seed%%S_results.json" python -m pathomentor.train --config configs\students\%STUDENT%.yaml --run-name %STUDENT%_mentor_fov%FOV%_seed%%S --arm mentor --fov %FOV% --seed %%S --data-root "%DATA%" --teacher-cache "%TEACHER%" --out-dir "%OUT%" || exit /b 1
)
python -m pathomentor.compare --runs "%OUT%" --out-dir "%OUT%\compare"
endlocal
