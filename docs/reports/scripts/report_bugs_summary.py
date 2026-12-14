"""Short, plain-language summary of the main errors found and how each was fixed."""
import sys

from replib import P, Spacer, W, build, cm, table

OUT = sys.argv[1]
c = [0.6 * cm, 6.9 * cm, W - 7.5 * cm]

def sec(title, rows):
    return [P(title, "h2"),
            table([["#", "Problem", "Fix"]] + rows, col_w=c, font=8.5)]

story = [
    P("Coronary 1D FFR: main errors and fixes", "title"),
    P("Short summary, 14 December 2026", "sub"),
    Spacer(1, 10),
    P("The main problems found while turning the solver into a working app for real "
      "patient meshes, each with its fix. All are fixed unless listed under "
      "<b>Still open</b>.", "box"),
]
story += sec("1. Blood-flow calculation (solver)", [
    ["1", "Blood mass was slowly lost inside vessels (inlet and outlet flow differed by 19%)",
     "Corrected the calculation; the difference is now about 0"],
    ["2", "Two lesions very close together made the solver crawl and give FFR = 18,146",
     "Close lesions are merged into one"],
    ["3", "Small bumps in measured vessels made FFR go above 1",
     "Vessel size is smoothed before solving"],
    ["4", "Too little friction: pressure loss too small compared with 3D",
     "Friction raised; error vs 3D fell from 0.125 to 0.044"],
    ["5", "Impossible results (e.g. FFR -5) were shown as valid",
     "A safety check now refuses impossible results"],
])
story += sec("2. How much blood flows (boundary conditions)", [
    ["6", "Same fixed flow for every outlet: 2-4x too much flow",
     "Flow now set from vessel size"],
    ["7", "Flow at maximum dilation (hyperemia) still too low, so real lesions looked healthy",
     "New rule based on cardiac output; finds both real lesions in the test data"],
])
story += sec("3. Reading the vessels from the STL mesh", [
    ["8", "Wrong units (mm vs cm) went unnoticed: a 13 mm \"heart\"",
     "The app refuses sizes that are not heart-sized"],
    ["9", "The aorta was traced as if it were coronary arteries", "Aorta is detected and skipped"],
    ["10", "Aneurysms (swollen vessels) made normal vessels look 70-80% blocked",
     "Aneurysms left out of the \"healthy size\" reference"],
    ["11", "Closed (capped) meshes had no open ends to start from",
     "Caps found and opened automatically"],
    ["12", "Tiny holes in the surface grew fake vessels", "Holes under 0.15 mm ignored"],
    ["13", "Left and right swapped on CT-scan meshes", "Option for the CT coordinate system"],
    ["14", "Large meshes ran out of memory; extraction took 19 minutes",
     "Work done in pieces; extraction now about 1 minute"],
])
story += sec("4. The app", [
    ["15", "Two solves at the same time overwrote each other's files",
     "Each solve gets its own private folder"],
    ["16", "An old result could be shown on a different tree", "Result must match the tree"],
    ["17", "Mac: the app window never appeared (3D view redrew itself 2,000 times/s)",
     "Turned off the setting that caused the loop"],
    ["18", "Mac: opening any STL crashed with \"Stack overflow\"",
     "Gave the background task more memory"],
    ["19", "Mac: iCloud hid the app's files, so it could not start",
     "Python environment moved out of iCloud"],
    ["20", "Packages for the new app missing from the install list", "Added"],
])
story += [P("Still open", "h2"), table([["#", "Problem", "Status"]] + [
    ["A", "Hyperemic flow prediction is the main weakness",
     "The cardiac-output rule helps but over-reads some borderline lesions"],
    ["B", "The safety check for broken geometry no longer triggers",
     "Needs a new check based on geometry"],
    ["C", "Very large aneurysms (patient 0173) still give the largest error", "Open"],
    ["D", "Branch names: the LAD is sometimes mixed up with a long diagonal", "Open"],
], col_w=c, highlight={i: "#fdf3e6" for i in range(1, 5)})]

build(OUT, story, "Coronary 1D FFR: main errors and fixes")
