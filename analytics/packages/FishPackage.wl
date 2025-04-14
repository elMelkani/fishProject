(* ::Package:: *)
BeginPackage["FishPackage`"];

bulkEquation1 = (I (v0*qx - \[Omega]) r[y] == -v0*n'[y] -  Dx*qx^2*r[y] +  Dy*r''[y]); 
bulkEquation2 = (I (\[Lambda]1*qx - \[Omega]) n[y] == -v1*r'[y] - KK*qx^2*n[y] + KK*n''[y]);
S := I*\[Beta]*qx - \[Gamma]*qx^2;
boundaryCondition1 = (r[y]*(v0*qx - \[Omega]) + S*I*v0*n[y] == 0) /. {y -> 0};
boundaryCondition2 = (r'[y] == 0) /. {y -> 0};
ass = {v1 > 0, v0 > 0, Dx > 0, Dy > 0, KK > 0, \[Gamma] > 0, \[Lambda]1 \[Element] Reals, \[Beta] \[Element] Reals, qx \[Element] Reals};

isExceptionalMatrix::usage = "Receives a matrix. Returns 100: exceptional, 1: degenerate, -1: unstable. 0: none";

Begin["`Private`"];

isExceptionalMatrix[mat_, \[Epsilon]_ ]:= 
Module[{vals, vecs, flag},
  1
(*Returns 10*i+j (ep) if eigenvalues at indices i and j are close together, -1 if not and if unstable, 0 otherwise.*)
];

End[];

EndPackage[];