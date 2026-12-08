// Command-line helpers of the drivers: "mode --key value ..." pairs,
// comma-separated lists and the variant names.
#pragma once

#include <cctype>
#include <map>
#include <string>
#include <vector>
#include "ozaki.h"

using std::string;
using std::vector;

inline std::map<string, string> parse(int argc, char** argv) {
  std::map<string, string> a;
  for (int i = 2; i + 1 < argc; i += 2) a[argv[i] + 2] = argv[i + 1];
  return a;
}
inline vector<int> ints(const string& s) {
  vector<int> v;
  for (size_t p = 0; p < s.size();) {
    size_t q = s.find(',', p);
    v.push_back(std::stoi(s.substr(p, q - p)));
    p = q == string::npos ? s.size() : q + 1;
  }
  return v;
}
inline vector<string> strs(const string& s) {
  vector<string> v;
  for (size_t p = 0; p < s.size();) {
    size_t q = s.find(',', p);
    v.push_back(s.substr(p, q - p));
    p = q == string::npos ? s.size() : q + 1;
  }
  return v;
}
inline vector<double> dbls(const string& s) {
  vector<double> v;
  for (size_t p = 0; p < s.size();) {
    size_t q = s.find(',', p);
    v.push_back(std::stod(s.substr(p, q - p)));
    p = q == string::npos ? s.size() : q + 1;
  }
  return v;
}
inline string get(std::map<string, string>& a, const char* k, const char* d) {
  return a.count(k) ? a[k] : d;
}

// Variant given by its name (any case), its number or v<number>, with an
// optional suffix b8 or -b8 (balanced 8-bit slices for Pairwise and
// Levelwise). Returns 0 for anything else.
inline int variant(string s, bool* b8 = nullptr) {
  for (char& c : s) c = (char)std::tolower((unsigned char)c);
  const bool e = s.size() > 2 && s.compare(s.size() - 2, 2, "b8") == 0;
  if (e) s.erase(s.size() - (s[s.size() - 3] == '-' ? 3 : 2));
  if (b8) *b8 = e;
  if (s.size() == 2 && s[0] == 'v') s.erase(0, 1);
  if (s.size() == 1 && s[0] >= '1' && s[0] <= '6') return s[0] - '0';
  for (int v = 1; v <= 6; ++v)
    if (s == oz_variant_name(v)) return v;
  return 0;
}
// Name of a variant in the output, e.g. "fused-8" or "levelwise-b8".
inline string variant_label(int v, bool b8 = false) {
  return string(oz_variant_name(v)) + (b8 ? "-b8" : "");
}
