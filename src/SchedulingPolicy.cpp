/*
 * SchedulingPolicy.cpp - the three policies (see include/SchedulingPolicy.h).
 */
#include "SchedulingPolicy.h"

/*----------------------
   ArrivalOrderPolicy
----------------------*/

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {

}

ArrivalOrderPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy();
}

/*----------------------
   ShortestJobPolicy
----------------------*/

std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> ret = new 
}

ShortestJobPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy();
}

/*----------------------
   LongestPrefixPolicy
----------------------*/

std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {

}

LongestPrefixPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy();
}