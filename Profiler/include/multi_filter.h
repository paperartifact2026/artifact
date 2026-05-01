#ifndef ANNS_MULTI_FILTER_H
#define ANNS_MULTI_FILTER_H

#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

namespace ANNS {

    /**
     * Type of condition for a single field in a multi-field filter.
     */
    enum class ConditionType {
        ANY,        // -1 or -2: No constraint
        EXACT,      // Single value match
        OR_SET,     // Match any value in set (1|2|3)
        RANGE       // Value in range (min<max)
    };

    /**
     * Represents a condition for a single field.
     */
    struct FilterCondition {
        ConditionType type = ConditionType::ANY;
        float exact_value = 0.0f;       // For EXACT
        std::vector<float> or_values;   // For OR_SET
        float range_min = 0.0f;         // For RANGE
        float range_max = 0.0f;         // For RANGE

        // Check if a base label value satisfies this condition
        bool matches(float value) const {
            switch (type) {
                case ConditionType::ANY:
                    return true;
                case ConditionType::EXACT:
                    return std::fabs(value - exact_value) < 0.5f; // Tolerance for float comparison
                case ConditionType::OR_SET:
                    for (float v : or_values) {
                        if (std::fabs(value - v) < 0.5f) return true;
                    }
                    return false;
                case ConditionType::RANGE:
                    return value >= range_min && value <= range_max;
            }
            return false;
        }
    };

    /**
     * Multi-field filter: vector of conditions for all fields.
     */
    struct MultiFilter {
        std::vector<FilterCondition> conditions;

        // Check if a base vector's labels satisfy ALL conditions
        bool matches(const std::vector<float>& base_labels) const {
            if (conditions.size() > base_labels.size()) return false;
            for (size_t i = 0; i < conditions.size(); ++i) {
                if (!conditions[i].matches(base_labels[i])) {
                    return false;
                }
            }
            return true;
        }
    };

    /**
     * Parse a single field condition from a string token.
     * Examples:
     *   "-1" or "-2" -> ANY
     *   "12" -> EXACT(12)
     *   "(1|2|3)" -> OR_SET([1,2,3])
     *   "(10.5<50.2)" -> RANGE(10.5, 50.2)
     */
    inline FilterCondition parse_condition(const std::string& token) {
        FilterCondition cond;
        std::string s = token;
        
        // Trim whitespace
        s.erase(0, s.find_first_not_of(" \t"));
        s.erase(s.find_last_not_of(" \t") + 1);

        if (s == "-1" || s == "-2") {
            cond.type = ConditionType::ANY;
        } else if (s.front() == '(' && s.back() == ')') {
            std::string inner = s.substr(1, s.size() - 2);
            if (inner.find('<') != std::string::npos) {
                // RANGE: (min<max)
                cond.type = ConditionType::RANGE;
                size_t pos = inner.find('<');
                cond.range_min = std::stof(inner.substr(0, pos));
                cond.range_max = std::stof(inner.substr(pos + 1));
            } else {
                // OR_SET: (v1|v2|v3)
                cond.type = ConditionType::OR_SET;
                std::stringstream ss(inner);
                std::string val;
                while (std::getline(ss, val, '|')) {
                    cond.or_values.push_back(std::stof(val));
                }
            }
        } else {
            // EXACT: single value
            cond.type = ConditionType::EXACT;
            cond.exact_value = std::stof(s);
        }
        return cond;
    }

    /**
     * Parse a full query line into a MultiFilter.
     * Format: "12 & -1 & (1|2|3) & 2 & -1 & -1 & (1<34) & (23<1000)"
     */
    inline MultiFilter parse_query_line(const std::string& line) {
        MultiFilter filter;
        std::stringstream ss(line);
        std::string token;
        while (std::getline(ss, token, '&')) {
            filter.conditions.push_back(parse_condition(token));
        }
        return filter;
    }

    /**
     * Load all queries from a query file.
     * Each line is one query in the multi-filter format.
     */
    inline std::vector<MultiFilter> load_query_filters(const std::string& filepath) {
        std::vector<MultiFilter> filters;
        std::ifstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open query filter file: " << filepath << std::endl;
            return filters;
        }
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty()) {
                filters.push_back(parse_query_line(line));
            }
        }
        file.close();
        return filters;
    }

} // namespace ANNS

#endif // ANNS_MULTI_FILTER_H
