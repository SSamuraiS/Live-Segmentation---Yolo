@echo off
setlocal

:: ==========================================
:: CONFIGURATION
:: ==========================================
:: If you know your OpenCV path, set it here (folder containing OpenCVConfig.cmake)
:: typically: C:\opencv\build
set "OPENCV_DIR=C:\opencv\build"

:: ==========================================
:: AUTOMATIC DETECTION (Simple Attempt)
:: ==========================================
if "%OPENCV_DIR%"=="" (
    if exist "C:\opencv\build" set "OPENCV_DIR=C:\opencv\build"
    if exist "C:\tools\opencv\build" set "OPENCV_DIR=C:\tools\opencv\build"
)

:: ==========================================
:: CHECK & BUILD
:: ==========================================

cd cpp_src
if not exist build mkdir build
cd build

echo.
echo ========================================
echo  BUILDING LIVE SEGMENTATION APP
echo ========================================

if "%OPENCV_DIR%"=="" (
    echo ⚠️ OpenCV path not set automatically.
    echo CMake will attempt to find it in system PATH.
    echo.
    cmake ..
) else (
    echo ✅ Using OpenCV at: %OPENCV_DIR%
    cmake .. -DOpenCV_DIR="%OPENCV_DIR%"
)

if %errorlevel% neq 0 (
    echo.
    echo ❌ CMake Configuration Failed!
    echo.
    echo PRO TIP:
    echo 1. Edit this file (build_cpp.bat)
    echo 2. Set OPENCV_DIR to your opencv/build folder.
    echo    (Example: set "OPENCV_DIR=C:\opencv\build")
    echo.
    pause
    exit /b
)

echo.
echo 🔨 Compiling...
cmake --build . --config Release

if %errorlevel% neq 0 (
    echo.
    echo ❌ Build Failed.
    pause
    exit /b
)

cd ..
echo.
echo ========================================
echo  ✅ BUILD SUCCESS!
echo ========================================
echo.
echo Run the app with:
echo cpp_src\build\Release\YoloLiveSeg.exe
echo.
pause
