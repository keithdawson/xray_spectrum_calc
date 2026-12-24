$DeployDir = "deploy_linux"
$WheelsDir = "$DeployDir\wheels"

If (!(Test-Path $DeployDir)) { New-Item -ItemType Directory -Force -Path $DeployDir }
If (!(Test-Path $WheelsDir)) { New-Item -ItemType Directory -Force -Path $WheelsDir }

# Download Miniconda for Linux (Offline installer, Python 3.11 specific)
$MinicondaUrl = "https://repo.anaconda.com/miniconda/Miniconda3-py311_23.11.0-2-Linux-x86_64.sh"
$MinicondaSh = "$DeployDir\Miniconda3-py311_23.11.0-2-Linux-x86_64.sh"
Write-Host "Downloading Miniconda for Linux..."
Invoke-WebRequest -Uri $MinicondaUrl -OutFile $MinicondaSh

# Download wheels
Write-Host "Downloading Python wheels for Linux..."
# Note: --only-binary=:all: ensures we only get wheels, no source dists that require compilation
pip download -d $WheelsDir --platform manylinux2014_x86_64 --python-version 3.11 --only-binary=:all: -r requirements.txt

# Copy application files
Write-Host "Copying application files..."
Copy-Item "app.py" -Destination $DeployDir -Force
Copy-Item "app_settings.py" -Destination $DeployDir -Force
Copy-Item "apply_filter_and_fluorescence.py" -Destination $DeployDir -Force
Copy-Item "spectrum_utils.py" -Destination $DeployDir -Force
Copy-Item "scatter_transport.py" -Destination $DeployDir -Force
Copy-Item "source_spectrum.py" -Destination $DeployDir -Force
Copy-Item "fluorescence_k_data.py" -Destination $DeployDir -Force
Copy-Item "bundled_data.py" -Destination $DeployDir -Force
Copy-Item "ct_materials.py" -Destination $DeployDir -Force
Copy-Item "ct_optimizer.py" -Destination $DeployDir -Force
Copy-Item "ct_physics.py" -Destination $DeployDir -Force
Copy-Item "emission_optimizer.py" -Destination $DeployDir -Force
Copy-Item "exposure_planner.py" -Destination $DeployDir -Force
Copy-Item "test_fluorescence_physics.py" -Destination $DeployDir -Force
Copy-Item "*.csv" -Destination $DeployDir -Force
Copy-Item "pyne_edpl" -Destination $DeployDir -Recurse -Force
# Raw ENDF source files and metadata are not read at runtime
Remove-Item "$DeployDir\pyne_edpl\*.txt" -Force -ErrorAction SilentlyContinue
Remove-Item "$DeployDir\pyne_edpl\*_metadata.csv" -Force -ErrorAction SilentlyContinue
Copy-Item "install_and_run.sh" -Destination $DeployDir -Force
Copy-Item "requirements.txt" -Destination $DeployDir -Force

Write-Host "Linux packaging complete. Tar/GZ the '$DeployDir' directory."
