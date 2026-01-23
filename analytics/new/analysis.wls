#!/usr/bin/env wolframscript

(*--------------------------
LOADING PACKAGE
--------------------------*)

scriptDir = DirectoryName[$InputFileName];
parentDir = DirectoryName[scriptDir];
pkgFile = FileNameJoin[{parentDir, "packages", "FishPackageNew.wl"}];
(* Print["Exists? ", FileExistsQ[pkgFile]]; *)
Check[
  Print["Trying to load: ", pkgFile];
  Get[pkgFile],
  Print["ERROR while loading package"];
  Quit[1];
];
Print["Package loaded successfully"];

(*--------------------------
DEFINING COLOURS AND PRINT SETTINGS
--------------------------*)

(*Defining colours for output and determining terminal width*)
esc = Association["reset" -> "\033[1;0m", "black" -> "\033[1;30m", "red" -> "\033[1;31m",  "green" -> "\033[1;32m", "yellow" -> "\033[1;33m",  "blue" -> "\033[1;34m", "magenta" -> "\033[1;35m"];
cB = "\033[1;34m"
cG = "\033[1;32m"
cM = "\033[1;35m"
cY = "\033[1;33m"
cR = "\033[1;31m"
cW = "\033[1;0m" 

terminalWidth = Import["!tput cols", "String"] // ToExpression;
rightAligner[str1_, str2_] := Print[str1, StringPadLeft[str2, terminalWidth - StringLength@str1 - StringLength@str2 - 2]]
On[Assert]

(*--------------------------
PRINTING DEFINITIONS
--------------------------*)


Print[cW, "---DEFINITIONS..."]

Print[cB, "The bulk equation for density is:", cM]
rightAligner["\t"<>ToString[eqnBulkDensity, InputForm], "..(2)"]
Print[cB, "The bulk equation for polarization is:", cM]
rightAligner["\t"<>ToString[eqnBulkPolarization, InputForm], "..(2)"]
Print[cB, "The kinematic boundary condition is:", cM]
rightAligner["\t"<>ToString[eqnInterfaceKinematic, InputForm], "..(3)"]
Print[cB, "The dynamical boundary condition is:", cM]
rightAligner["\t"<>ToString[eqnInterfaceDynamic, InputForm], "..(4)"]
Print[cB, "Throughout we shall be using the following assumptions to simplify analytics:"]
Print[cM,"\t", ass]

(*--------------------------
BULK ANALYSIS
--------------------------*)


Print[cW, "---BULK ANALYSIS..."]

Print[cB, "We substitute the exponentials ", cG, "~Exp[I*qy*y]", cB, " as the fields, eliminate the amplitudes of the fields and get the bulk dispersion relation:"]
Print[cY, bulkDispersion]

Print[cB, "\nFor given qx and \[Omega] we can find the corresponding value of qy."]
Print[cG, "qy^2 = ", qySquaredHydro]

Print[cB, "The solved value for ", cG, "h(q, \[Omega])", cB, " in terms of the surface noise ", cG, "bb(q, \[Omega])", cB, " is"]
Print[cG, "h = ", hSolved]

Quit[1];

(*Assert[qySquaredNon != qySquaredHydro]*)


expansionPowerForQyHydro = 2
qySquaredHydroSeries = Collect[doubleExpansion[qySquaredHydro, qx, \[Omega], expansionPowerForQyHydro], {\[Omega], qx}, mySimplify]
qyHydroSeries = Refine[Sqrt@qySquaredHydroSeries, ass]

Print[cB, "The qy that goes to zero at this limit is non-analytical at the origin. Call this one hydrodynamic. We expand its square (which is analytical) in powers of qx and \[Omega] up to highest power ", cG, expansionPowerForQyHydro, cB, " and then take the square root.", cR, " Note that we need to ensure the imaginary part is negative but it is not possible to impose this at this stage."]
Print[cG, "qy^2 = ", qySquaredHydroSeries]
(* Print["qy = ", qyHydroSeries] *)

expansionPowerForQyNon = 2
qyNonSeries = Collect[doubleExpansion[Sqrt@qySquaredNon, qx, \[Omega], expansionPowerForQyNon], {\[Omega], qx}, mySimplify]
sign = Simplify[Sign@Im@qyNonSeries/.{qx->0, \[Omega]->0}, ass] (*sign of imaginary part of leading term*)
qyNonSeries = Refine[-sign*qyNonSeries]
Print[cB, "The other qy doesn't go to zero at this limit and so is analytical at the origin. Call this one non-hydrodynamic. We expand this qy in powers of qx and \[Omega] up to highest power ", cG, expansionPowerForQyNon, cB, ". We also multiply with ", cG, -sign, cB, " to ensure negative imaginary part."]
Print[cG, "qy = ", qyNonSeries]

Print[cW, "\n---INTERFACE ANALYSIS..."](*------------INTERFACE ANALYSIS*)

r1 = qy1* v0*c1;
n1 = (I (Dx qx^2 + Dy qy1^2) - qx  v0 + \[Omega])*c1;
r2 = qy2* v0*c2;
n2 = (I (Dx qx^2 + Dy qy2^2) - qx  v0 + \[Omega])*c2;
substitutes = {
  r -> Function[y, r1*Exp[I*qy1*y] + r2*Exp[I*qy2*y]],
  n -> Function[y, n1*Exp[I*qy1*y] + n2*Exp[I*qy2*y]]
  }
boundary1 = boundaryCondition1 /. substitutes
boundary2 = boundaryCondition2 /. substitutes


Solve[boundary2 /.
  c1 -> 1, {c2}](*This one clearly shows that c2 is very small since \
qy1 is very small*)
Simplify[Solve[boundary1 /. c1 -> 1, {c2}], Join[ass, {qx != 0}]]

surfaceRelationRaw =
 Simplify[Eliminate[(boundary1 && boundary2), {c2}],
  Join[ass, {c1 != 0, qy1 != qy2, qy1 != -qy2}]](*Linear in omega*)

Print[cB, "Now we substitute a sum of two exponentials as the solution. Eliminating all amplitudes, the surface relation is:"]
Print[cG, surfaceRelationRaw]
Print[cB, "All that we need to do now is to sub in the values of the qy which will provide us the surface dispersion relation:"]
(*
surfaceDispersion = FullSimplify[surfaceRelationRaw/.{qy1->qyHydroSeries, qy2->qyNonSeries}, ass]

Print[cY, surfaceDispersion]
*)
(*
Print[cB, "Asymptotically solving this equation for \[Omega] at qx->0"]
yes = AsymptoticSolve[surfaceDispersion, {\[Omega]}, {qx, 0, 1}]
Print[cR, yes]
Print["Asymptotic solve fails. Perhaps we can try playing with its settings of performance goal etc."]
*)

Print[cW, "---NEW STRATEGY..."]

qy1Raw = mySimplify[(qy1/.Solve[surfaceRelationRaw/.qy2->qyNonSeries, qy1])[[1]]]
newPower = 2
Print[cB, "An alternate strategy is to sub in the power series of qy2 and solve for qy1 in the raw dispersion relation. We expand the square of this value of the hydrodynamic qy in powers of qx and \[Omega] to order ", cG, newPower]
qySquaredHydroBoundarySeries = Collect[doubleExpansion[qy1Raw^2, qx, \[Omega], newPower], {\[Omega], qx}, mySimplify]
Print[cG, "qy = ", qySquaredHydroBoundarySeries]

Print[cB, "Now we  equate it to the one calculated using bulk. This gives us the surface dispersion relation."]
finalEquation = (qySquaredHydroBoundarySeries == qySquaredHydroSeries)
Print[cY, finalEquation]

finalSolutionPower = 2
sols = AsymptoticSolve[finalEquation, {\[Omega]}, {qx, 0, finalSolutionPower}]
Print[cB, "After asymptotic solving by expanding \[Omega] in powers of qx up to power ", cG, finalSolutionPower, cB, ". We got ", cG, Length[sols], cB, " solutions for \[Omega]. We can plug these values back and find qy[qx]."]
count = 1
While[count <= Length[sols],
Print[cB, "Solution ", cG,  count, cB, " :"];
omAsqx = mySimplify@(\[Omega]/.sols[[count]]);
Print[cG, "\[Omega] = ", Collect[Normal@Series[omAsqx, {qx,0,2}], mySimplify] ];
qyAsqxSquared = mySimplify[qySquaredHydroSeries/.{\[Omega]->omAsqx }];
Print[cG, "qy = ", Collect[Normal@Series[Sqrt@qyAsqxSquared, {qx, 0, 2}], mySimplify] ];
count += 1]
