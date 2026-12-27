#include "tokenIndex.hpp"
#include <type_traits>
static_assert(std::is_trivially_copyable<CTokenIndex>::value, "qsort requires a trivial index");
