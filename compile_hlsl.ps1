# compile_hlsl.ps1 - Compile HLSL shaders to SPIR-V using DXC
# Run this script from the project root directory

$ErrorActionPreference = "Stop"

# Find Vulkan SDK
$VulkanSDK = $env:VULKAN_SDK
if (-not $VulkanSDK) {
    Write-Error "VULKAN_SDK environment variable not set. Please install the Vulkan SDK."
    exit 1
}

$DXC = Join-Path $VulkanSDK "Bin\dxc.exe"
if (-not (Test-Path $DXC)) {
    Write-Error "DXC not found at $DXC. Please ensure Vulkan SDK is properly installed."
    exit 1
}

Write-Host "Using DXC from: $DXC" -ForegroundColor Green

# Create output directory
$OutputDir = "shaders\hlsl"
if (-not (Test-Path $OutputDir)) {
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
}

# Include directory for HLSL headers
$IncludeDir = "shaders\hlsl"

# Common DXC arguments for Vulkan SPIR-V output
$CommonArgs = @(
    "-spirv"                        # Output SPIR-V
    "-fspv-target-env=vulkan1.2"    # Target Vulkan 1.2
    "-fvk-use-dx-layout"            # Use DirectX-style layout
    "-fvk-use-dx-position-w"        # W=1 for clip space
    "-O3"                           # Optimization level
    "-I", $IncludeDir               # Include directory
)

function Compile-HLSL {
    param(
        [string]$InputFile,
        [string]$OutputFile,
        [string]$Entry,
        [string]$Profile
    )
    
    Write-Host "Compiling: $InputFile -> $OutputFile" -ForegroundColor Cyan
    
    $DxcArgs = $CommonArgs + @(
        "-T", $Profile              # Shader profile
        "-E", $Entry                # Entry point
        "-Fo", $OutputFile          # Output file
        $InputFile                  # Input file
    )
    
    $Process = Start-Process -FilePath $DXC -ArgumentList $DxcArgs -Wait -NoNewWindow -PassThru
    
    if ($Process.ExitCode -eq 0) {
        Write-Host "  Success!" -ForegroundColor Green
        return $true
    } else {
        Write-Host "  FAILED (exit code: $($Process.ExitCode))" -ForegroundColor Red
        return $false
    }
}

Write-Host "`n=== Compiling HLSL Shaders ===" -ForegroundColor Yellow

$Success = $true

# Main glTF vertex shader
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\main.vert.hlsl" `
    -OutputFile "shaders\hlsl\main.vert.spv" `
    -Entry "main" `
    -Profile "vs_6_0")

# Main glTF fragment shader (with ray marching)
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\main.frag.hlsl" `
    -OutputFile "shaders\hlsl\main.frag.spv" `
    -Entry "main" `
    -Profile "ps_6_0")

# Shadow map vertex shader
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\shadow.vert.hlsl" `
    -OutputFile "shaders\hlsl\shadow.vert.spv" `
    -Entry "main" `
    -Profile "vs_6_0")

# Shadow map fragment shader
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\shadow.frag.hlsl" `
    -OutputFile "shaders\hlsl\shadow.frag.spv" `
    -Entry "main" `
    -Profile "ps_6_0")

# Depth prepass fragment shader
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\depth_prepass.frag.hlsl" `
    -OutputFile "shaders\hlsl\depth_prepass.frag.spv" `
    -Entry "main" `
    -Profile "ps_6_0")

# Raymarch vertex shader
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\raymarch.vert.hlsl" `
    -OutputFile "shaders\hlsl\raymarch.vert.spv" `
    -Entry "main" `
    -Profile "vs_6_0")

# Raymarch fragment shader
$Success = $Success -and (Compile-HLSL `
    -InputFile "shaders\hlsl\raymarch.frag.hlsl" `
    -OutputFile "shaders\hlsl\raymarch.frag.spv" `
    -Entry "main" `
    -Profile "ps_6_0")

Write-Host "`n=== Compilation Complete ===" -ForegroundColor Yellow

if ($Success) {
    Write-Host "All shaders compiled successfully!" -ForegroundColor Green
} else {
    Write-Host "Some shaders failed to compile." -ForegroundColor Red
    exit 1
}

# List compiled files
Write-Host "`nCompiled SPIR-V files:" -ForegroundColor Cyan
Get-ChildItem -Path "shaders\hlsl\*.spv" | ForEach-Object {
    $Size = [math]::Round($_.Length / 1KB, 2)
    Write-Host "  $($_.Name) ($Size KB)"
}
