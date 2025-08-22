// header-only string encryption
// self-made by krnvlx0 on discord
// syntax: X(""); or X(L"");

#pragma once
#include <array>
#include <cstdint>
#include <type_traits>

#if defined(_MSC_VER)
#define XSTR_NOINLINE __declspec(noinline)
#else
#define XSTR_NOINLINE __attribute__((noinline))
#endif

namespace xstr {
    template <size_t N>
    constexpr uint64_t fnv1a_64(const char(&s)[N]) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < N; ++i) { h ^= static_cast<unsigned char>(s[i]); h *= 1099511628211ull; }
        return h;
    }

    constexpr uint64_t mix64(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33; return x;
    }

    constexpr uint64_t seed_ct(unsigned line, unsigned counter, uint64_t fileh, uint64_t timeh) {
        return mix64(fileh ^ (uint64_t(line) << 32) ^ counter ^ timeh ^ 0x9E3779B97F4A7C15ULL);
    }

    constexpr uint64_t xs64(uint64_t x) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        return x * 2685821657736338717ULL;
    }

    template <class Char, size_t N, uint64_t K>
    struct obf {
        static_assert(std::is_same_v<Char, char> || std::is_same_v<Char, wchar_t>, "only char/wchar_t");
        std::array<Char, N> data{};
        bool decoded{ false };

        // ensure compile-time
        constexpr obf(const Char(&s)[N]) {
            uint64_t st = K;
            for (size_t i = 0; i < N; ++i) {
                st = xs64(st + i);
                const uint64_t mask = (sizeof(Char) == 1) ? (st & 0xFFull)
                    : (st & 0xFFFFull);
                data[i] = static_cast<Char>(static_cast<uint64_t>(s[i]) ^ mask);
            }
        }

        XSTR_NOINLINE void decrypt_once() noexcept {
            if (decoded) return;
            uint64_t st = K;
            for (size_t i = 0; i < N; ++i) {
                st = xs64(st + i);
                const uint64_t mask = (sizeof(Char) == 1) ? (st & 0xFFull)
                    : (st & 0xFFFFull);
                data[i] = static_cast<Char>(static_cast<uint64_t>(data[i]) ^ mask);
            }
            decoded = true;
        }

        // implicit pointer for apis
        operator const Char* () noexcept { decrypt_once(); return data.data(); }

        ~obf() { for (auto& c : data) c = Char{}; }
    };

    template <uint64_t K, class Char, size_t N>
    constexpr auto make(const Char(&s)[N]) {
        using C = std::remove_cv_t<Char>;
        return obf<C, N, K>(s);
    }

}

// helper
#define XSTR_CHAR_T(S) std::remove_cv_t<std::remove_reference_t<decltype(*(S))>>

#define X(S) ([&]() -> const XSTR_CHAR_T(S)* {                                   \
    constexpr uint64_t _x_file = ::xstr::fnv1a_64(__FILE__);                      \
    constexpr uint64_t _x_time = ::xstr::fnv1a_64(__TIME__);                      \
    constexpr uint64_t _x_key  = ::xstr::seed_ct(__LINE__, __COUNTER__, _x_file, _x_time); \
    static auto _x_obj = ::xstr::make<_x_key>(S);                                 \
    return (const XSTR_CHAR_T(S)*)_x_obj; \
}())