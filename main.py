import numpy as np
import math
import matplotlib.pyplot as plt
import math

class Value:
    def __init__(self,data,_children=(),_op=()):
        self.data=data
        self._prev=set(_children)
        self._op=_op
        self.grad=0.0
        self._backward=lambda:None
    
    def __repr__(self):
        return f"Value(data={self.data})"
    
    def __add__(self,other):
        out = Value(self.data+other.data, (self,other),'+')
        def _backward():
            self.grad+=1.0*out.grad
            other.grad+=1.0*out.grad
        out._backward=_backward
        return out
        
    
    def __mul__(self,other):
        out = Value(self.data*other.data, (self,other),'*')
        def _backward():
            self.grad+=other.data*out.grad
            other.grad+=self.data*out.grad
        out._backward=_backward
        return out
    
    def tanh(self):
        x=self.data
        t=((math.exp(2*x)-1)/(math.exp(2*x)+1))
        out=Value(t,(self,),'tanh')

        def _backward():
            self.grad=(1-t**2)*out.grad
        out._backward=_backward
        return out
    
    def backward(self):
        topo=[]
        visited=set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for i in v._prev:
                    build_topo(i)
                topo.append(v)
        build_topo(self)

        self.grad=1.0
        for node in reversed(topo):
            node._backward()


x1=Value(2.0)
x2=Value(0.0)

w1,w2=Value(-3.0),Value(1.0)
b=Value(6.87)
x1w1=x1*w1
x2w2=x2*w2

x1w1x2w2=x1w1+x2w2
n=x1w1x2w2+b
o=n.tanh()

o.backward()