@echo off
set PYTHON_VER=3.8
echo CUDA disabled.
set CUDA_VISIBLE_DEVICES=-1
for /f %%i in ('py -%PYTHON_VER% -c "import datetime; print(datetime.datetime.now().strftime('%%y%%m%%d_%%H%%M'))"') do set DT=%%i
py -%PYTHON_VER% benchmark.py > "benchmark-%DT%.txt"
