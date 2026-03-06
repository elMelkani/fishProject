(* ::Package:: *)
BeginPackage["FishPackageNew`"];

(**Functions*)
quickSimplify::usage ="Simplifies an expression using ass as assumptions and a time constraint to avoid Mathematica getting stuck"
quickFullSimplify::usage ="FullSimplifies an expression using ass as assumptions and a time constraint to avoid Mathematica getting stuck"
printEquation::usage="Prints equation in the form stuff == 0 with stuff neatly arranged according to coefficients of powers of the p_i"
doubleExpansion::usage="Expands f in orders of p_i assuming they are of same order"
mySqrt::usage="Square root of a numeric quantity taking the branch with negative imaginary part. Remains unevaluated for non-numeric arguments"

(**Bulk information*)
eqnBulkDensity = (I (v0*qx - \[Omega]) r[y] == -v0*n'[y] - Dx*qx^2*r[y]); 
eqnBulkPolarization = (I (\[Lambda]1*qx - \[Omega]) n[y] == -v1*r'[y] - KK*qx^2*n[y] + KK*n''[y] + \[Zeta][y]);

(**Interface information*)
eqnInterfaceKinematic = (I*(v0*qx - \[Omega])*h - v0*n[y] == 0) /. {y -> 0};
eqnInterfaceDynamic = (r[y] + I \[Gamma] \[Omega] h == 0) /. {y -> 0};

(**Global assumptions*)
ass = {v1 > 0, v0 > 0, Dx > 0, KK > 0, \[Gamma] > 0, \[Lambda]1 \[Element] Reals, qx \[Element] Reals};

(**Define variables for values which will be computed in the private context*)
qy; bb; (*these are only symbols with no values but the context should not be private*)
ratioOfAmplitudes; bulkDispersion; qySquaredHydro; qyNumerical;
c0Solved; rAtZero; nAtZero; hSolved;
boundaryDispersion; om2InTermsOfOm1; analyticalRoot1; analyticalRoot2;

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

(*--------------------------
BULK ANALYSIS
--------------------------*)

(* IN ABSENCE OF NOISE *)
substitutes = {
  r -> Function[y, r0*Exp[I*qy*y]], 
  n -> Function[y, n0*Exp[I*qy*y]]
};
ratioOfAmplitudes = (r0 /. Solve[eqnBulkDensity /. substitutes, {r0}])[[1]] /. {n0 -> 1};
(*ratio of r0 and n0 for a solution of bulk; determines eigenvector components*)

eq1 = eqnBulkDensity /. substitutes;
eq2 = eqnBulkPolarization /. Join[substitutes, {\[Zeta] -> Function[y, 0]}];
bulkDispersion = FullSimplify[Eliminate[eq1 && eq2, {r0}], Assumptions -> Join[ass, {n0 != 0}]];(*Bulk dispersion equation*)
qySquaredHydro = temp /. Solve[bulkDispersion /. qy -> Sqrt[temp], temp][[1]];(*Value of qySquared as function of omega and qx*)
qyNumerical = mySqrt@qySquaredHydro;

Clear[eq1, eq2, substitutes];

(* IN PRESENCE OF NOISE *)

(*
# Mathematica is unable to do everything in an automated fashion. Here is how we could have attempted it:

newAbs[x_] := x*(2*HeavisideTheta[x] - 1)
# Use this as Abs function since its second derivative gives the delta function.

gre[x_] := Exp[-I qy newAbs[x]]
# This is proportional to the green's function where x should be y - yPrime

g0[y_] := Integrate[Exp[-I qy gre[y - yP]] \[Zeta][yP], {yP, -\[Infinity], 0}]
# This is the convoluted noise. However, Mathematica is unable to compute derivatives of it so we use the handwritten formulae below.
*)

subsGreen = {
   g'[y] -> h[y], 
   g''[y] -> -qy^2 g[y] - 2 I qy \[Zeta][y]
}; 
(*this is the essential behaviour of the integral g0; h is a symbol for now*)
inhomoSubs = {n -> (A*g[#] &), r -> ((-I A*rat)/qy *g'[#] &)};
(*we shall later substitute rat to be ratioOfAmplitudes and the values of g and g' using subs Green*)

eq1 = FullSimplify[eqnBulkDensity /. inhomoSubs, Assumptions -> g'[y] != 0];
(*Becomes true automatically just as rat is subbed in*)
eq2 = eqnBulkPolarization /. inhomoSubs;
temp = FullSimplify[eq2 /. subsGreen];
eqnInhomo1 = FullSimplify[temp, Assumptions -> {\[Zeta][y] != 0, g[y] == 0}];
eqnInhomo2 = FullSimplify[temp, Assumptions -> {\[Zeta][y] == 0, g[y] != 0}];
(*Equation should be true for all zeta and g so split.*)
(*Both equations are in only one variable: A. On eliminating just gives back bulk dispersion.*)

solForA = Simplify[(A /. Solve[eqnInhomo1, A][[1]])];
solForA = Simplify[solForA /. {rat -> ratioOfAmplitudes}];

newSubs = {
  n -> Function[y, c0 Exp[I*qy*y] + solForA g[y]],
  r -> Function[y, ratioOfAmplitudes*c0 Exp[I*qy*y] -I (solForA*ratioOfAmplitudes/qy) g'[y]]
  };

subsGreenAtZero = {g[0] -> bb, g'[0] -> -I qy bb};
(*How the convoluted noise behaves at zero*)

Clear[subsGreen, inhomoSubs, eq1, eq2, temp, eqnInhomo1, eqnInhomo2];

(*--------------------------
INTERFACE ANALYSIS
--------------------------*)

bcEq1 = FullSimplify[(eqnInterfaceKinematic /. newSubs) /. subsGreenAtZero];
c0Solved = FullSimplify@Together@FullSimplify@(c0 /. Solve[bcEq1, c0][[1]]);

nAtZero = FullSimplify[n[0] /. (newSubs /. c0 -> c0Solved) /. subsGreenAtZero];
rAtZero = FullSimplify[r[0] /. (newSubs /. c0 -> c0Solved) /. subsGreenAtZero];

finalEqn = FullSimplify[eqnInterfaceDynamic /. {r[0] -> rAtZero}];

hSolved = h/.Solve[finalEqn, h][[1]];

Clear[bcEq1, finalEqn, solForA];

(**Analytical roots of dispersion*)

r1 = c1*(Numerator@ratioOfAmplitudes)
n1 = c1*(Denominator@ratioOfAmplitudes)
substitutes = {r -> Function[y, r1*Exp[I*qy*y]], 
  n -> Function[y, n1*Exp[I*qy*y]]}
boundaryDispersion = Simplify[
  Eliminate[eqnInterfaceDynamic && eqnInterfaceKinematic, {h}] /. substitutes, Join[ass, {c1 != 0}]
]

Clear[r1, n1, c1, substitutes];

om2InTermsOfOm1 = -((I (KK (om1 - v0)^2 (om1^2 - om1 (v0 + \[Lambda]1) + 
       v0 (v1 + \[Lambda]1)) + 
    Dx v0 v1 (om1^2 + v0 \[Lambda]1 - 
       om1 (v0 + 2 om1 v0 v1 \[Gamma]^2 + \[Lambda]1))))/(
 v0 (-om1 + v0) v1 (-2 om1 + v0 + 
    2 om1 v0 v1 \[Gamma]^2 + \[Lambda]1)));

numerator = -v0 - \[Lambda]1 - Sqrt[v0^2 - 2 v0 \[Lambda]1 + 4 v0^2 v1 \[Gamma]^2 \[Lambda]1 + \[Lambda]1^2]
denominator = 2 (-1 + v0 v1 \[Gamma]^2)

om1Value = numerator/denominator
analyticalRoot1 = om1Value*qx;

numerator = -v0 - \[Lambda]1 + Sqrt[v0^2 - 2 v0 \[Lambda]1 + 4 v0^2 v1 \[Gamma]^2 \[Lambda]1 + \[Lambda]1^2]

om1Value = numerator/denominator
analyticalRoot2 = om1Value*qx;

End[];

EndPackage[];