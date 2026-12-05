// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/linalg.hpp>

#include "ut.hpp"

using namespace hotfish::linalg;

int main() {
    using namespace boost::ut;
    constexpr auto P = GL2Fp::p;

    "modular_arithmetic"_test = [] {
        auto a = GL2Fp(P - 1, 0, 0, P - 3);
        auto b = GL2Fp(P - 1, 0, 0, 77);
        auto c = a * b;
        expect(c.m[0][0] == 1_i);
        expect(c.m[1][1] == (P - 231)) << "mul overflow";
        c = inverse(b);
        expect(c.m[0][0] == (P - 1)) << "inverse fail";
        expect(P - c.m[1][1] == 29946013106671350ull) << "inverse fail";
        a = GL2Fp(3, 7, 5, 11);
        b = GL2Fp(13, 17, 23, 29);
        expect(a * b != b * a) << "noncommutativity fail";
        c = inverse(a);
        expect(c * a == GL2Fp::I()) << "inverse fail";
        c = inverse(a * b);
        expect(c * a == inverse(b)) << "inverse fail";
    };
}