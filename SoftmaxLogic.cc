#include "SoftmaxLogic.h"

void softmax(std::vector<float> &t){
    if(t.empty()) return;
    float maxN = *std::max_element(t.begin(), t.end());
    float sum = 0;
    for(float &x : t) 
    {
        x = std::exp(x - maxN);
        sum += x;
    }
    if(sum == 0) return;
    for(float &x : t) x /= sum;
}