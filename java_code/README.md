# Java image perturbation baselines

Requires Java 21. No external Java libraries are needed.
From java_code/ in PowerShell:

```powershell
New-Item -ItemType Directory -Force build | Out-Null
$sources = Get-ChildItem src/main/java -Recurse -Filter *.java | ForEach-Object FullName
javac -d build $sources
java -cp build org.example.Main ../images/car_0.95.png generated
```

Main enables the checkerboard patch by default. Change the switches in Main.java
to select Square, SimBA-inspired or PGD-inspired baselines. These Java methods do
not query YOLO or compute gradients. PGDAttack.java is a bounded random-noise
baseline; the actual targeted gradient-based PGD is implemented in Python.
Image outputs are raw and difference maps are separate. generated/ is ignored.
