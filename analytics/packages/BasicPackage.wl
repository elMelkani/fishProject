(* ::Package:: *)
BeginPackage["BasicPackage`"];

(**Functions*)
quickSimplify::usage ="Simplifies an expression using ass as assumptions and a time constraint to avoid Mathematica getting stuck"
quickFullSimplify::usage ="FullSimplifies an expression using ass as assumptions and a time constraint to avoid Mathematica getting stuck"
printEquation::usage="Prints equation in the form stuff == 0 with stuff neatly arranged according to coefficients of powers of the p_i"
doubleExpansion::usage="Expands f in orders of p_i assuming they are of same order"
mySqrt::usage="Square root of a numeric quantity taking the branch with negative imaginary part. Remains unevaluated for non-numeric arguments"

(**Bulk information*)
eqnBulkDensity = (I (v0*qx - \[Omega]) r[y] == -v0*n'[y] - Dx*qx^2*r[y] + Dy*r''[y]); 
eqnBulkPolarization = (I (\[Lambda]1*qx - \[Omega]) n[y] == -v1*r'[y] - KK*qx^2*n[y] + KK*n''[y] + \[Zeta][y]);

(**Interface information*)
S := I*\[Beta]*qx - \[Gamma]*qx^2;
eqnInterfaceForce = (r[y] == h*S) /. {y -> 0};
eqnInterfaceKinematic = (I*(v0*qx - \[Omega])*h + -v0*n[y] == 0) /. {y -> 0};
eqnInterfaceDiffusiveCurrent = (r'[y] == 0) /. {y -> 0};

(**Global assumptions*)
ass = {v1 > 0, v0 > 0, Dx > 0, Dy > 0, KK > 0, \[Gamma] > 0, \[Lambda]1 \[Element] Reals, \[Beta] \[Element] Reals, qx \[Element] Reals};

Begin["`Private`"];

(**Functions*)

quickSimplify[exp_] := Simplify[exp, Assumptions -> ass, TimeConstraint -> 0.3];

quickFullSimplify[exp_] := FullSimplify[exp, Assumptions -> ass, TimeConstraint -> 0.3];

printEquation[eq_, p1_, p2_, p3_] := Module[{lhs},
  lhs = eq[[1]] - eq[[2]];
  Expand@Collect[lhs, {p1, p2, p3}, Style[#, Darker@Green] &] == 0
];

doubleExpansion[f_, p1_, p2_, order_] := Module[{seriesTerms},
  seriesTerms = Normal[
    Series[f /. {p1 -> t*p1, p2 -> t*p2}, {t, 0, order}]
  ] /. {t -> 1};
  seriesTerms (* + O[p1]^(order+1) + O[p2]^(order+1)*)
];

mySqrt[z_?NumericQ] := If[Im@Sqrt@z > 0, -Sqrt@z, +Sqrt@z];

End[];

EndPackage[];