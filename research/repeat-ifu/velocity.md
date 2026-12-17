# Velocity-dependent morphology check

Exploratory use of the two existing NIRSpec cubes. Compare blue and red
[O III] 5008 photocenters at the measured visit redshifts. Work at the
pre-existing gas centers in gas.csv. Use a Gaussian spatial weight of
σ = 0.14″, limit radius to 0.32″, and use channels from 15 to 145 km/s
on each side. Subtract continuum from channels at 600–1500 km/s
absolute velocity. Determine response to noise and detector edges
by adding a point-like source with the measured line peak and width
to offset spectral regions in the same spaxels. Reject trials with
incomplete central coverage or nonpositive integrated flux in a half.
Require consistent directions within 45° and a displacement larger
than 99% of controls in each visit before considering velocity structure.
This is a sensitivity diagnostic, with correlated windows and known
contaminants. It does not supply global false-alarm probabilities.
