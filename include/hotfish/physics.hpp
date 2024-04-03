#ifndef INC_HOTFISH_PHYSICS_HPP
#define INC_HOTFISH_PHYSICS_HPP

#ifdef __CUDACC__

// Taylor series of 1/x^2 fitted at a=1, rebased to a=0 by applying zeta
// regularization to the resulting (divergent series) coefficients. This behaves
// a lot better than the `smoothInvsq` k-continuous polynomial version and is
// first-order smooth except at the origin.
__device__ inline float zetaregInvsq(float x) {
    const float coefficients[]{
        1.0f / 100000000, -5.0f / 85022341, 92.0f / 57986809, 1178.0f / 32626301, 1128.0f / 11232131, -616107.0f / 90065135,
        -166879.0f / 1510684, 3755626.0f / 78236915, -1688987.0f / 34629245, 3680725.0f / 74212616, -3843837.0f / 76144819,
        5062319.0f / 98427528, -2272089.0f / 43310680, 4583790.0f / 85555831, -2717116.0f / 49587495, 1507645.0f / 26859888,
        -3108689.0f / 53966898, 4671.0f / 78848, -3250433.0f / 53222400, 8183.0f / 129600, -33953.0f / 518400, 275.0f / 4032,
        -863.0f / 12096, 3.0f / 40, -19.0f / 240, 1.0f / 12, -1.0f / 12 + 7943728.0f / 7004819};
    const int taylorTerms = 28;

    if (abs(x) >= 1) return 1 / (x * x);

    float sum = 0;
    for (int i = 0; i < taylorTerms; ++i) sum = sum * x + coefficients[i];
    return sum;
}

// Fitted polynomial that matches 1/x^2 and its derivatives to 3rd order at x=1,
// and meets the origin at f(x) = 1/2 with vanishing gradient.
__device__ inline float smoothInvsq(float x) {
    const float coefficients[]{-18, 125.0f / 2, -74, 30, 0, 1.0f / 2};
    const int terms = 6;

    x = abs(x);
    if (x >= 1) return 1 / (x * x);

    float sum = 0;
    for (int i = 0; i < terms; ++i) sum = sum * x + coefficients[i];
    return sum;
}

#endif // __CUDACC__

#endif // INC_HOTFISH_PHYSICS_HPP