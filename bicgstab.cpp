#include "./lib/eigen/eigen-3.4.0/Eigen/Eigen"
#include "lib/eigen/eigen-3.4.0/Eigen/src/IterativeLinearSolvers/IncompleteLUT.h"
#include <iostream>
#include <random>


int main(){
    int n = 1000;
    Eigen::VectorXd x(n), b(n);
    std::default_random_engine gen;
    std::uniform_real_distribution<double> dist(0.0,1.0);

    int rows=n;
    int cols=n;

    std::vector<Eigen::Triplet<double> > tripletList;
    for(int i=0;i<rows;++i)
        for(int j=0;j<cols;++j)
        {
           auto v_ij=dist(gen);                         //generate random number
           if(v_ij < 0.1)
           {
               tripletList.push_back({i,j,v_ij});      //if larger than treshold, insert it
           }
        }
    Eigen::SparseMatrix<double> A(rows,cols);
    A.setFromTriplets(tripletList.begin(), tripletList.end());   //create the matrix
   
    // fill A and b
    Eigen::BiCGSTAB<Eigen::SparseMatrix<double>, Eigen::IncompleteLUT<double>> solver;
    solver.setTolerance(1e-9);
    solver.compute(A); // or use constructor: BiCGSTAB<SparseMatrix<double>> solver(A);
    x = solver.solve(b);
    std::cout << "#iterations:     " << solver.iterations() << std::endl;
    std::cout << "estimated error: " << solver.error() << std::endl;
}
