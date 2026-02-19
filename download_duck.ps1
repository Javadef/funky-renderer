# Download Duck glTF model
$url = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/master/2.0/Duck/glTF/Duck.gltf"
$binUrl = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/master/2.0/Duck/glTF/Duck0.bin"

New-Item -ItemType Directory -Force -Path "models" | Out-Null

Write-Host "Downloading Duck.gltf..."
Invoke-WebRequest -Uri $url -OutFile "models/Duck.gltf"

Write-Host "Downloading Duck0.bin..."
Invoke-WebRequest -Uri $binUrl -OutFile "models/Duck0.bin"

Write-Host "Duck model downloaded successfully!"
