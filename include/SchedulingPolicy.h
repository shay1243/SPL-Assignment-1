/*
 * SchedulingPolicy.h - decides the ORDER in which the server examines waiting requests (spec 4.4.6).
 *
 * choose() returns a permutation of the indices of `eligible`: the index of the request
 * to examine first comes first. It must not change the requests or the GPUs.
 * In all policies, ties are broken by the lower request id.
 *   ArrivalOrderPolicy  - lower admissionCycle first
 *   ShortestJobPolicy   - fewer blocks first: getBlocksForMemory(getMaxNeededMemory())
 *   LongestPrefixPolicy - longer cached prefix h first (max over all GPUs; 0 for embedding)
 *
 * The Server owns its policy (a pointer to the base class), so the policy needs clone().
 */
#ifndef SCHEDULING_POLICY_H_
#define SCHEDULING_POLICY_H_

#include <vector>

class Request;
class GPU;

struct mergeValue
{
    int value;
    int index;
    int requestId;
};


// Abstract base class (pure virtual functions).
class SchedulingPolicy {
public:
    // virtual: the Server deletes the policy through a SchedulingPolicy*.
    virtual ~SchedulingPolicy() = default;
    virtual std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const = 0;
    virtual SchedulingPolicy* clone() const = 0;

protected:
    void mergeSort(std::vector<mergeValue>& arr, int left, int right) const;
    void merge(std::vector<mergeValue>& arr, int left, int mid, int right) const;
};

class ArrivalOrderPolicy : public SchedulingPolicy { 
    public:
        virtual std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const;
        virtual ArrivalOrderPolicy* clone() const;
};
class ShortestJobPolicy : public SchedulingPolicy {
    public: 
        virtual std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const;
        virtual ShortestJobPolicy* clone() const;
};
class LongestPrefixPolicy : public SchedulingPolicy {
    public:
        virtual std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const;
        virtual LongestPrefixPolicy* clone() const;
};


#endif