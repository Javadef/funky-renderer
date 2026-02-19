# Download all Sponza textures
$baseUrl = "https://raw.githubusercontent.com/cx20/gltf-test/master/tutorialModels/Sponza/glTF/"
$textures = @(
    "5823059166183034438.jpg", "6667038893015345571.jpg", "7441062115984513793.jpg",
    "8114461559286000061.jpg", "3628158980083700836.jpg", "3455394979645218238.jpg",
    "7645212358685992005.jpg", "6151467286084645207.jpg", "8783994986360286082.jpg",
    "2299742237651021498.jpg", "4975155472559461469.jpg", "3371964815757888145.jpg",
    "7056944414013900257.jpg", "4675343432951571524.jpg", "7815564343179553343.jpg",
    "2374361008830720677.jpg", "2775690330959970771.jpg", "332936164838540657.jpg",
    "2185409758123873465.jpg", "6593109234861095314.jpg", "17876391417123941155.jpg",
    "466164707995436622.jpg", "4601176305987539675.jpg", "4910669866631290573.jpg",
    "9288698199695299068.jpg", "3827035219084910048.jpg", "755318871556304029.jpg",
    "2411100444841994089.jpg", "8481240838833932244.jpg", "759203620573749278.jpg",
    "6772804448157695701.jpg", "2969916736137545357.jpg", "8747919177698443163.jpg",
    "white.png"
)

cd models
foreach ($tex in $textures) {
    if (!(Test-Path $tex)) {
        Write-Host "Downloading $tex..."
        try {
            Invoke-WebRequest -Uri ($baseUrl + $tex) -OutFile $tex -ErrorAction Stop
        } catch {
            Write-Host "  Failed: $tex"
        }
    } else {
        Write-Host "  Already exists: $tex"
    }
}
Write-Host "Done!"
