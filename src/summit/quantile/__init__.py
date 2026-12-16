"""Genetic covariance across the quantiles of a trait.

A trait is turned into eleven functions of its rank within strata (``phenotypes``): the rank-normal score, indicators of seven
cut-offs and three smooth functions. A GWAS of each and SUMMIT rg fits of every pair (``plan``) give their genetic covariance
matrix with aligned delete-one-block jackknife replicates (``matrix``). ``stats`` tests whether the matrix has rank one (one
genetic index of the trait under any monotone scale), and gives the heritability and genetic correlation at each cut-off on the
liability scale with their split into the genetics of the level and of the spread.

Command line: ``summit quantile {phenotypes,plan,collect,report}``. See docs/wiki/Quantile-genetics.md.
"""
