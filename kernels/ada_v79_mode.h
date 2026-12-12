// SPDX-License-Identifier: ISC
#pragma once
#if defined(ADA_V82_B_PACK)
#if !defined(ADA_V82_B_LUT) || !defined(ADA_V81_DESCENDING) || !defined(ADA_V80_SIGNED)
#error V82 requires the exact V81 descending signed path and shared B LUT
#endif
#define ADA_PAIR_REVISION "V82"
static constexpr unsigned ADA_PAIR_REVISION_NUMBER=82u;
static constexpr bool ADA_PAIR_SIGNED_TAGS=true;
static constexpr const char* ADA_V79_BACKEND="SCAN32_4x2_V82_B_LUT_TRANSPOSE";
static constexpr const char* ADA_V79_FN="v82_b_lut_transpose";
#elif defined(ADA_V81_DESCENDING)
#define ADA_PAIR_REVISION "V81"
static constexpr unsigned ADA_PAIR_REVISION_NUMBER=81u;
static constexpr bool ADA_PAIR_SIGNED_TAGS=true;
static constexpr const char* ADA_V79_BACKEND="SCAN32_4x2_V81_DESCENDING_SIGNED";
static constexpr const char* ADA_V79_FN="v81_descending_signed";
#elif defined(ADA_V80_SIGNED)
#define ADA_PAIR_REVISION "V80"
static constexpr unsigned ADA_PAIR_REVISION_NUMBER=80u;
static constexpr bool ADA_PAIR_SIGNED_TAGS=true;
static constexpr const char* ADA_V79_BACKEND="SCAN32_4x2_V80_SIGNED_TAGS";
static constexpr const char* ADA_V79_FN="v80_signed_pair_tags";
#else
#define ADA_PAIR_REVISION "V79"
static constexpr unsigned ADA_PAIR_REVISION_NUMBER=79u;
static constexpr bool ADA_PAIR_SIGNED_TAGS=false;
static constexpr const char* ADA_V79_BACKEND="SCAN32_4x2_V79_PACKED_ANCHOR_PAIRED_REPLAY";
static constexpr const char* ADA_V79_FN="v79_paired_anchor";
#endif
