/*
 * SchedulingPolicy.cpp - the three policies (see include/SchedulingPolicy.h).
 */
#include "SchedulingPolicy.h"
#include "Request.h"

/*----------------------
   ArrivalOrderPolicy
----------------------*/

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<mergeValue> requestSorter;

    for (int i = 0; i < static_cast<int>(eligible.size()); i++) {
        mergeValue curr = {eligible[i]->getAdmissionCycle(), i, eligible[i]->getId()};
        requestSorter.push_back(curr);
    }
    
    mergeSort(requestSorter, 0, eligible.size() - 1);

    std::vector<int> order;
    for (size_t i = 0; i < requestSorter.size(); i++)
        order.push_back(requestSorter[i].index);
    
    return order;
}

ArrivalOrderPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy();
}

/*----------------------
   ShortestJobPolicy
----------------------*/

std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<mergeValue> requestSorter;

    for (int i = 0; i < static_cast<int>(eligible.size()); i++) {
        mergeValue curr = {static_cast<int>(gpus[0].getBlocksForMemory(eligible[i]->getMaxNeededMemory())), i,
            eligible[i]->getId()};
        requestSorter.push_back(curr);
    }
    
    mergeSort(requestSorter, 0, eligible.size() - 1);

    std::vector<int> order;
    for (size_t i = 0; i < requestSorter.size(); i++)
        order.push_back(requestSorter[i].index);
    
    return order;
}

ShortestJobPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy();
}

/*----------------------
   LongestPrefixPolicy
----------------------*/

std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<mergeValue> requestSorter;

    for (int i = 0; i < static_cast<int>(eligible.size()); i++) {
        size_t bestPrefix(0);
        for (size_t j = 0; j < gpus.size(); j++)
        {
            PrefixMatch prefix = eligible[i]->findLongestPrefix(gpus[j]);
            if(prefix.matchedTokens > bestPrefix)
                bestPrefix = prefix.matchedTokens;
        }
        mergeValue curr = {-(static_cast<int>(bestPrefix)), i, eligible[i]->getId()}; // changed best prefix to minus so use the mergesort normally
        requestSorter.push_back(curr);
    }
    
    mergeSort(requestSorter, 0, eligible.size() - 1);

    std::vector<int> order;
    for (size_t i = 0; i < requestSorter.size(); i++){
        order.push_back(requestSorter[i].index);
    }
    // no need to reverse because bestPrefix was entered with a minus so the sort is good
    return order;
}

LongestPrefixPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy();
}

void SchedulingPolicy::merge(std::vector<mergeValue>& arr, int left, int mid, int right) const{

    int n1 = mid - left + 1;
    int n2 = right - mid;

    // Create temp vectors
    std::vector<mergeValue> L(n1), R(n2);

    // Copy data to temp vectors L[] and R[]
    for (int i = 0; i < n1; i++)
        L[i] = arr[left + i];
    for (int j = 0; j < n2; j++)
        R[j] = arr[mid + 1 + j];

    int i = 0, j = 0;
    int k = left;

    // Merge the temp vectors back 
    // into arr[left..right]
    while (i < n1 && j < n2) {
        if (L[i].value < R[j].value || (L[i].value == R[j].value && L[i].requestId < R[j].requestId)) {
            arr[k] = L[i];
            i++;
        }
        else {
            arr[k] = R[j];
            j++;
        }
        k++;
    }

    // Copy the remaining elements of L[], 
    // if there are any
    while (i < n1) {
        arr[k] = L[i];
        i++;
        k++;
    }

    // Copy the remaining elements of R[], 
    // if there are any
    while (j < n2) {
        arr[k] = R[j];
        j++;
        k++;
    }
}

// begin is for left index and end is right index
// of the sub-array of arr to be sorted
void SchedulingPolicy::mergeSort(std::vector<mergeValue>& arr, int left, int right) const{
    if (left >= right)
        return;

    int mid = left + (right - left) / 2;
    mergeSort(arr, left, mid);
    mergeSort(arr, mid + 1, right);
    merge(arr, left, mid, right);
}