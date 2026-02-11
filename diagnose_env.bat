@echo off
echo ================================= > env_log.txt
echo DIAGNOSTIC LOG >> env_log.txt
echo ================================= >> env_log.txt

echo [CHECK 1] Checking CMake... >> env_log.txt
where cmake >> env_log.txt 2>&1
if %errorlevel% equ 0 (
    echo FOUND_CMAKE >> env_log.txt
    cmake --version >> env_log.txt
) else (
    echo MISSING_CMAKE >> env_log.txt
)

echo. >> env_log.txt
echo [CHECK 2] Checking CL (Visual Studio Compiler)... >> env_log.txt
where cl >> env_log.txt 2>&1
if %errorlevel% equ 0 (
    echo FOUND_CL >> env_log.txt
) else (
    echo MISSING_CL >> env_log.txt
    echo NOTE: VS Code is NOT Visual Studio Compiler. >> env_log.txt
)

echo. >> env_log.txt
echo [CHECK 3] Checking OpenCV Path... >> env_log.txt
if exist "C:\opencv\build\OpenCVConfig.cmake" (
    echo FOUND_OPENCV_CONFIG_ROOT >> env_log.txt
) else (
    if exist "C:\opencv\build\x64\vc16\lib\opencv_world4110.lib" (
         echo FOUND_OPENCV_LIB >> env_log.txt
    ) else (
         echo MISSING_OPENCV_FILES >> env_log.txt
    )
)
type env_log.txt
