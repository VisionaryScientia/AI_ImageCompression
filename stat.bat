@echo off
set PYTHON_VER=3.8
set CUDA_VISIBLE_DEVICES=-1
rem py -%PYTHON_VER% -m cProfile -s tottime compress.py -v ./images/test/PB080003.JPG ./compressed > perform.txt
py -%PYTHON_VER% compress.py -v ./images/test/PB080003.JPG ./compressed
rem py -%PYTHON_VER% compress.py -v ./images/decsai/decsai11.gif ./compressed

