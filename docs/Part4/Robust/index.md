# 导论

## 问题描述
&emsp;&emsp;一般的鲁棒优化（Robust Optimization, **RO**）的形式为[^1]：

$$
\begin{equation}\label{robust-problem}\tag{1-1}
\begin{split}
\min\quad&f_0(\boldsymbol{x}) \\
\mathrm{s.t.}\quad&f_i(\boldsymbol{x},\boldsymbol{u}_i)\leq0\quad\forall\boldsymbol{u}_i\in\mathcal{U}_i,i\in[m]
\end{split}
\end{equation}
$$

其中，$\boldsymbol{x}\in\mathbb{R}^n$是决策变量；$f_0,f_i:\mathbb{R}^n\rightarrow\mathbb{R}$是函数；假设**不确定性参数**（uncertainty parameter）$\boldsymbol{u}_i\in\mathbb{R}^k$在**不确定性集合**（uncertainty set）$\mathcal{U}_i\subseteq\mathbb{R}^k$中任意选取，并且$\mathcal{U}_i$是**闭的**（closed）。注意，此笔记使用$[m]$表示集合$\{1,2,...,m\}$。

&emsp;&emsp;问题 $\ref{robust-problem}$ 的目标是在所有干扰实现$\boldsymbol{u}_i$的干扰下，实现在所有可行的最优解中找到最小成本的解$\boldsymbol{x}^*$。如果$\mathcal{U}_i$是连续集，那么 $\ref{robust-problem}$ 就具有无限数量的约束。观察不等式约束$f_i(\boldsymbol{x},\boldsymbol{u}_i)\leq0$可以发现，要使得所有的$\boldsymbol{u}_i\in\mathcal{U}_i$都满足该不等式，就需要找到$f_i(\boldsymbol{x},\boldsymbol{u}_i)$的最大值满足这个不等式即可，也就是：

$$
\sup\limits_{\boldsymbol{u}_i\in\mathcal{U}_i}\quad f_i(\boldsymbol{x},\boldsymbol{u}_i)\quad\leq 0
$$

当$\mathcal{U}_i$是<u>闭的</u>，上述$\sup$要求可直接转化为更好处理的$\max$。由此，我们就能得到$\ref{robust-problem}$的**鲁棒对等**（robust counterpart）问题[^2]：

$$
\begin{equation}\tag{1-2}\label{robust-counterpart}
\begin{split}
\min\quad&f_0(\boldsymbol{x}) \\
\mathrm{s.t.}\quad&\max\limits_{\boldsymbol{u}_i\in\mathcal{U}_i}\quad f_i(\boldsymbol{x},\boldsymbol{u}_i)\leq0\quad i\in[m]
\end{split}
\end{equation}
$$

&emsp;&emsp;我们将**鲁棒可行集**（robust feasible set）定义为：

$$
\begin{equation}\tag{1-3}\label{robust-feasible-set}
X(\mathcal{U})=\{\boldsymbol{x}|f_i(\boldsymbol{x},\boldsymbol{u}_i)\leq0,\forall\boldsymbol{u}_i\in\mathcal{U}_i,i\in[m]\}
\end{equation}
$$

[^1]: D. Bertsimas, D. B. Brown, and C. Caramanis, “Theory and Applications of Robust Optimization,” SIAM Rev., vol. 53, no. 3, pp. 464–501, Jan. 2011, doi: 10.1137/080734510.
[^2]: Aharon Ben-Tal, Laurent El Ghaoui, and Arkadi Nemirovski, Robust Optimization. Princeton University Press, 2009. [Online]. Available: http://ieeexplore.ieee.org/document/9452591

## 基本观察

&emsp;&emsp;对于问题 $\ref{robust-problem}$ 我们有以下直截了当的事实： 

1. 目标函数不受不确定性参数的影响这一事实并不失一般性。

    &emsp;&emsp;因为，如果目标函数带有不确定性参数变为$f_0(\boldsymbol{x},\boldsymbol{u}_0),\forall \boldsymbol{u}_0\in\mathcal{U}_0$。那么，我们总是可以引入一个辅助<u>变量</u>$t$，使其转化为附加约束，而目标函数即为最小化$t$： 

    $$
    \begin{align*}
    \min\quad& t \\
    \mathrm{s.t.}\quad&\max_{\boldsymbol{u}_0\in\mathcal{U}_0}f_0(\boldsymbol{x},\boldsymbol{u}_0)\leq t
    \end{align*}
    $$

2. 我们假设不确定性集的形式为$\mathcal{U}=\mathcal{U}_1\times\cdots\times\mathcal{U}_m$也不失一般性。 

    &emsp;&emsp;如果我们有不确定性集$\mathcal{U}$，那么$(\boldsymbol{u}_1,...,\boldsymbol{u}_m)\in\mathcal{U}$为 $\ref{robust-problem}$ 所需要的，而 $\ref{robust-problem}$ 中$\mathcal{U}_i$就可视为$\mathcal{U}$沿着相应维度的投影。

3. 这个框架也包含了没有不确定性的情况，这时候$\mathcal{U}_i$就是**单峰的**（singleton）。 

    &emsp;&emsp;补充：集合是单峰的，表示该集合只有一个元素。

4. 问题 $\ref{robust-problem}$ 还包含决策向量和**干扰向量**（disturbance vector）比$\mathbb{R}^n$和$\mathbb{R}^k$更一般的形式，（比如，半正定优化中的$\mathbb{S}^n$）只需要改相应的定义即可。

&emsp;&emsp;总得来说，求解鲁棒优化问题，我们需要明白不确定集合$\mathcal{U}$有什么特征，这样我们才能够更好地处理鲁棒对等问题中的约束。将它转化为一般约束，从而使得鲁棒优化问题转化为一般的优化问题。


