@echo off
echo CHECKING_ENVIRONMENT_START
cmake --version >nul 2>&1
if %errorlevel% equ 0 (
    echo CMAKE_FOUND
) else (
    echo CMAKE_MISSING
)
cl >nul 2>&1
if %errorlevel% equ 0 (
    echo MSVC_FOUND
) else (
    echo MSVC_MISSING
)
echo CHECKING_ENVIRONMENT_END
