(* ::Package:: *)
BeginPackage["FishPackage`"];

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

(**Define variables for values which will be computed in the private context*)
ratioOfAmplitudes; qy; bulkDispersion; qySquaredHydro; qySquaredNon;
qy1; qy2; surfaceRelationRaw;
analyticalRoot1; analyticalRoot2;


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

(**Bulk solving*)
substitutes = {
  r -> Function[y, r0*Exp[I*qy*y]], 
  n -> Function[y, n0*Exp[I*qy*y]]
};
ratioOfAmplitudes = (r0 /. Solve[eqnBulkDensity /. substitutes, {r0}])[[1]] /. {n0 -> 1};(*ratio of r0 and n0 for a solution of bulk*)

eq1 = eqnBulkDensity /. substitutes;
eq2 = eqnBulkPolarization /. Join[substitutes, {\[Zeta] -> Function[y, 0]}];
bulkDispersion = FullSimplify[Eliminate[eq1 && eq2, {r0}], Assumptions -> Join[ass, {n0 != 0}]];(*Bulk dispersion equation*)

qyBulkSquared = temp /. Solve[bulkDispersion /. qy -> Sqrt[temp], temp];(*Bulk dispersion equation*)
qyBulkSquaredAtZero = Refine[qyBulkSquared /. {qx -> 0, \[Omega] -> 0}, ass];
{qySquaredHydro, qySquaredNon} = If[
   	qyBulkSquaredAtZero[[1]] == 0, {qyBulkSquared[[1]], qyBulkSquared[[2]]},
    qyBulkSquaredAtZero[[2]] == 0, {qyBulkSquared[[2]], qyBulkSquared[[1]]}
];

(**Interface solving*)

r1 = c1*(Numerator@ratioOfAmplitudes) /. {qy -> qy1};
n1 = c1*(Denominator@ratioOfAmplitudes) /. {qy -> qy1};
r2 = c2*(Numerator@ratioOfAmplitudes) /. {qy -> qy2};
n2 = c2*(Denominator@ratioOfAmplitudes) /. {qy -> qy2};
substitutes = {
  r -> Function[y, r1*Exp[I*qy1*y] + r2*Exp[I*qy2*y]],
  n -> Function[y, n1*Exp[I*qy1*y] + n2*Exp[I*qy2*y]]
};
boundary1 = Eliminate[eqnInterfaceForce && eqnInterfaceKinematic, {h}] /. substitutes;
boundary2 = eqnInterfaceDiffusiveCurrent /. substitutes;
Solve[boundary2 /.{c1 -> 1}, {c2}](*This one clearly shows that c2 is very small since qy1 is very small*)
Simplify[Solve[boundary1 /. c1 -> 1, {c2}], Join[ass, {qx != 0}]];
surfaceRelationRaw =
  Simplify[Eliminate[(boundary1 && boundary2), {c2}],
    Join[ass, {c1 != 0, qy1 != qy2, qy1 != -qy2}]];

(**Analytical roots of dispersion*)
dd = Sqrt[v0^2 + 4 v0 v1 \[Beta]^2 - 2 v0 \[Lambda]1 + \[Lambda]1^2];
om1 = 1/2 (v0+\[Lambda]1-Sqrt[v0^2+4 v0 v1 \[Beta]^2-2 v0 \[Lambda]1+\[Lambda]1^2]);
om2 = 0.5*(1/(Sqrt[-dd^2 v0 v1] (dd + v0 - \[Lambda]1))2 (Sqrt[
   dd^2 KK^2 v0^3 v1] - 2 Dx (v0 v1)^(3/2) \[Beta]^2 + 
   2 \[Beta] (-Sqrt[Dy KK] v0^2 v1 \[Beta]^2 + 
      v0^(5/2) v1^(3/2) \[Gamma] + Sqrt[dd^2 v0^3 v1^3] \[Gamma] + 
      v0 v1 (Dy Sqrt[v0 v1] \[Beta]^3 - 
         Sqrt[v0 v1] \[Gamma] \[Lambda]1 + \[Beta]^2 (-Sqrt[
             dd^2 Dy KK] + Sqrt[Dy KK] \[Lambda]1))) + 
   KK (Sqrt[v0^5 v1] + 
      2 (v0 v1)^(
       3/2) \[Beta]^2 (1 + \[Beta]^2) + \[Lambda]1 (-Sqrt[
          dd^2 v0 v1] - 2 Sqrt[v0^3 v1] + 
         Sqrt[v0 v1] \[Lambda]1) + \[Beta]^2 (Sqrt[dd^2 v0^3 v1] + 
         Sqrt[v0^5 v1] + \[Lambda]1 (-Sqrt[dd^2 v0 v1] - 
            2 Sqrt[v0^3 v1] + Sqrt[v0 v1] \[Lambda]1)))));
(*om2 = (4 v0 v1 \[Beta] (-Dx Sqrt[v0 v1] \[Beta] - dd Sqrt[Dy KK] \[Beta]^2 - Sqrt[Dy KK] v0 \[Beta]^2 + Dy Sqrt[v0 v1] \[Beta]^3 + dd Sqrt[v0 v1] \[Gamma] + Sqrt[v0^3 v1] \[Gamma] + Sqrt[Dy KK] \[Beta]^2 \[Lambda]1 - Sqrt[v0 v1] \[Gamma] \[Lambda]1) + 2 KK (1 + \[Beta]^2) (Sqrt[v0^5 v1] - 2 Sqrt[v0^3 v1] \[Lambda]1 + dd (Sqrt[v0^3 v1] - Sqrt[v0 v1] \[Lambda]1) + Sqrt[v0 v1] (2 v0 v1 \[Beta]^2 + \[Lambda]1^2)))/(Sqrt[-dd^2 v0 v1] (dd + v0 - \[Lambda]1));*)

analyticalRoot1 = om1*qx + om2*qx^2;
om1 = 1/2 (v0 + \[Lambda]1 + Sqrt[v0^2 + 4 v0 v1 \[Beta]^2 - 2 v0 \[Lambda]1 + \[Lambda]1^2]);
om2 = 1/(Sqrt[-dd^2 v0 v1] (dd - v0 + \[Lambda]1))(-Sqrt[
   dd^2 KK^2 v0^3 v1] - 2 Dx (v0 v1)^(3/2) \[Beta]^2 + 
  2 \[Beta] (-Sqrt[Dy KK] v0^2 v1 \[Beta]^2 + 
     v0^(5/2) v1^(3/2) \[Gamma] - Sqrt[dd^2 v0^3 v1^3] \[Gamma] + 
     v0 v1 (Dy Sqrt[v0 v1] \[Beta]^3 - 
        Sqrt[v0 v1] \[Gamma] \[Lambda]1 + \[Beta]^2 (Sqrt[
           dd^2 Dy KK] + Sqrt[Dy KK] \[Lambda]1))) + 
  KK (Sqrt[v0^5 v1] + 
     2 (v0 v1)^(
      3/2) \[Beta]^2 (1 + \[Beta]^2) + \[Lambda]1 (Sqrt[dd^2 v0 v1] - 
        2 Sqrt[v0^3 v1] + 
        Sqrt[v0 v1] \[Lambda]1) + \[Beta]^2 (-Sqrt[dd^2 v0^3 v1] + 
        Sqrt[v0^5 v1] + \[Lambda]1 (Sqrt[dd^2 v0 v1] - 
           2 Sqrt[v0^3 v1] + Sqrt[v0 v1] \[Lambda]1))));
analyticalRoot2 = om1*qx + om2*qx^2;
End[];

EndPackage[];