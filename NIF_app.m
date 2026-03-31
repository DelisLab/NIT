function mat = NIF_app(channels, tasks,Info,ST,Comm,dim_rdct,NICF,varargin)


%channels = a 4d tensor of shape [timepoints x channels x trials x participants]
%tasks = a 4d tensor of shape [timepoints x task parameters x trials x participants]
%Info = 'MI', 'II', 'PID'
%ST = 'spatial', 'space-time'
%Comm = '1', '2'
%dim_rdct = true or []
%NICF = true or []
%varargin
    %'clinical_score' = user must input clinical measure if NICF is true
    %'perms' =optional permutation count for feature selection (default 50)
    %'p-value' = default 0.05 for feature selection, user NICF input otherwise
    %'sigma' = default 2 for RBF kernel, user NICF input otherwise
    %'multiscale' = default false for multiscale clustering, user input otherwise 


T=size(channels,1);
S=size(channels,2);
Trls=size(channels,3);
P=size(channels,4);
if tasks
    Tsks=size(tasks,2);
    if numel(unique(tasks(:,1,1)))<=10
        discrete=True;
    end
end
switch Info
    case 'MI'
        switch ST
            case 'spatial'
                mat.networks={};mat.mi_spatial =[];
                combos_s=nchoosek(1:S,2);
                mask=tril(true(size(zeros(S,S))),-1);
                for p=1:P

                    
                    for ts=1:Trls

                        mis=[];
                        for i=1:length(combos_s)
                            mis=[mis;mi_gg(channels(:,combos_s(i,1),ts,p),channels(:,combos_s(i,2),ts,p ),true,false)];
                        end
                        A=squareform(mis);
                        [threshold] = modified_percolation_analysis(A);
                        A(A<threshold)=0;A(A<0)=0;
                        mat.mi_spatial = [mat.mi_spatial,A(mask)];
                        mat.networks=cat(1,mat.networks,A);

                    end
                end
                switch Comm
                    case '1'
                        [Opt_rank,M,Vs]=Divisive_Louvain(mat.networks);
                    case '2'
                        [Opt_rank,Vs,M]=Link_Consensus(mat.networks,1);
                end
                mat.modular_struct=M;
                if dim_rdct
                    [W,H] = opnmf(mat.mi_spatial,Opt_rank);
                    mat.W=W;
                    mat.H=H;
                end
            case 'space-time'
                combos_s=nchoosek(1:S,2);
                combos_t=[nchoosek(1:T,2);[[1:T];[1:T]]'];
                mask_s=tril(true(size(zeros(S,S))),-1);
                mask_t=tril(true(size(zeros(T,T))),-1);
                mat.mi_spacetime=[];mat.spatial_networks={};mat.temporal_networks={};
                for p=1:P
                    mis=[];
                    for i=1:length(combos_s)
                        for ii=1:length(combos_t)
                            t1=channels(combos_t(ii,1),combos_s(i,1),:,p);
                            t2=channels(combos_t(ii,2),combos_s(i,2),:,p);
                            mis=[mis;mi_gg(t1(:),t2(:),true,false)];
    
    
                        end
                    end
                    mis=reshape(mis,[length(combos_t),length(combos_s)]);
                
                    At={};As={};mis_s=[];mis_t=[];
                    for i=1:size(mis,1)
                        as=squareform(mis(i,:));
                        [threshold] = modified_percolation_analysis(as);
                        as(as<threshold)=0;as(as<0)=0;
                        As=cat(1,As,as);
                        mis_s=[mis_s,as(mask_s)];
                    end
                    mat.spatial_networks=cat(2,mat.spatial_networks,As);
                    for i=1:size(mis,2)
                        at=squareform(mis(1:(length(combos_t)-T),i))+diag(mis((length(combos_t)-T)+1:end,i));
                        [threshold] = modified_percolation_analysis(at);
                        at(at<threshold)=0;at(at<0)=0;
                        At=cat(1,At,at);
                        mis_t=[mis_t;[at(mask_t);diag(at)]];
                    end
                    mat.temporal_networks=cat(2,mat.temporal_networks,At);

                    mis_st=zeros(size(mis_s,1),size(mis_s,2));
                    for i=1:size(mis_s,1)
                        for ii=1:size(mis_s,2)
                            if mis_s(i,ii)>0 && mis_t(ii,i)>0
                                mis_st(i,ii)=mis_s(i,ii);
                            end
                        end
                    end
                    mat.mi_spacetime=cat(3,mat.mi_spacetime,mis_st);
                    
                end
                switch Comm
                    case '1'
                        [Opt_rank_S,MS,Vs]=Divisive_Louvain(mat.spatial_networks);
                        [Opt_rank_T,MT,Vs]=Divisive_Louvain(mat.temporal_networks);
                    case '2'
                        [Opt_rank_S,Vs,MS]=Link_Consensus(mat.spatial_networks,1);
                        [Opt_rank_T,Vs,MT]=Link_Consensus(mat.temporal_networks,1);
                end
                if dim_rdct
                    [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.mi_spacetime,[size(mat.mi_spacetime,1),...
                        size(mat.mi_spacetime,2)*size(mat.mi_spacetime,3)]),Opt_rank_T,Opt_rank_S,P);
                    mat.Wi=Wi;
                    mat.Acal=Acal;
                    mat.Wb=Wb;
                end

        end


    case 'II'
        switch ST
            case 'spatial'
                mat=struct;
                mat.Redundancy.spatial=[];mat.Synergy.spatial=[];mat.Task_irrelevant.spatial=[];
                mat.Task_irrelevant.networks={};mat.Redundancy.networks={};mat.Synergy.networks={};
                combos_s=nchoosek(1:S,2);
                combos_t=[nchoosek(1:T,2);[[1:T];[1:T]]'];
                mask_s=tril(true(size(zeros(S,S))),-1);
                mask_t=tril(true(size(zeros(T,T))),-1);
                for p=1:P
                    for ts=1:Trls
                        for tsk=1:Tsk
                            IIs=[];CMIs=[];
                            for i=1:length(combos_s)
                                if discrete
                                    cats=max(tasks(:,tsk,p))+1;
                                    I1=mi_model_gd(channels(:,combos_s(i,1),ts,p),tasks(:,tsk,p),cats,true,false);I1(I1<0)=0;
                                    I2=mi_model_gd(channels(:,combos_s(i,2),ts,p),tasks(:,tsk,p),cats,true,false);I2(I2<0)=0;
                                    I12=mi_model_gd(channels(:,combos_s(i,:),ts,p),tasks(:,tsk,p),cats,true,false);I12(I12<0)=0;
                                    IIs=[IIs;-((I1+I2)-I12)];
                                    [CMI I] = gcmi_ccd(channels(:,combos_s(i,1),ts,p), channels(:,combos_s(i,2),ts,p), tasks(:,tsk,p), cats);
                                    CMIs=[CMIs;CMI];
                                else
                                    I1=mi_gg(channels(:,combos_s(i,1),ts,p),tasks(:,tsk,p),true,false);I1(I1<0)=0;
                                    I2=mi_gg(channels(:,combos_s(i,2),ts,p),tasks(:,tsk,p),true,false);I2(I2<0)=0;
                                    I12=mi_gg(channels(:,combos_s(i,:),ts,p),tasks(:,tsk,p),true,false);I12(I12<0)=0;
                                    IIs=[IIs;-((I1+I2)-I12)];

                                    CMI = gcmi_ccc(channels(:,combos_s(i,1),ts,p), channels(:,combos_s(i,2),ts,p), tasks(:,tsk,p));
                                    CMIs=[CMIs;CMI];
                                end
                            end
                            Syn=IIs;Syn(Syn<0)=0;
                            Red=IIs;Red(Red>0)=0;
                            A=squareform(Red);
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            mat.Redundancy.spatial = [mat.Redundancy.spatial,A(mask)];
                            mat.Redundancy.networks=cat(1,mat.Redundancy.networks,{A});

                            A=squareform(Syn);
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            mat.Synergy.spatial = [mat.Synergy.spatial,A(mask)];
                            mat.Synergy.networks=cat(1,mat.Synergy.networks,{A});

                            
                            A=squareform(CMIs);
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            mat.Task_irrelevant.spatial = [mat.Task_irrelevant.spatial,A(mask)];
                            mat.Task_irrelevant.networks=cat(1,mat.Task_irrelevant.networks,{A});

                        end

                    end
                end
                switch Comm
                    case '1'
                        [Opt_rank_R,MR,Vs]=Divisive_Louvain(mat.Redundancy.networks);
                        [Opt_rank_S,MS,Vs]=Divisive_Louvain(mat.Synergy.networks);
                        [Opt_rank_CMI,MCMI,Vs]=Divisive_Louvain(mat.Task_irrelevant.networks);
                    case '2'
                        [Opt_rank_S,Vs,MS]=Link_Consensus(mat.Synergy.networks,1);
                        [Opt_rank_R,Vs,MR]=Link_Consensus(mat.Redundancy.networks,1);
                        [Opt_rank_CMI,Vs,MCMI]=Link_Consensus(mat.Task_irrelevant.networks,1);
                end
                mat.Redundancy.modular_struct=MR;
                mat.Synergy.modular_struct=MS;
                mat.Task_irrelevant.modular_struct=MCMI;
                if dim_rdct
                    [W,H] = opnmf(mat.Redundancy.spatial,Opt_rank_R);
                    mat.Redundancy.W=W;
                    mat.Redundancy.H=H;
                    
                    [W,H] = opnmf(mat.Synergy.spatial,Opt_rank_S);
                    mat.Synergy.W=W;
                    mat.Synergy.H=H;

                    [W,H] = opnmf(mat.Task_irrelevant.spatial,Opt_rank_CMI);
                    mat.Task_irrelevant.W=W;
                    mat.Task_irrelevant.H=H;

                end
            case 'space-time'
                mat=struct;
                mat.Redundancy.ST=[];mat.Synergy.ST=[];mat.Unique.ST=[];mat.Task_irrelevant.ST=[];
                mat.Redundancy.spatial_networks={};mat.Synergy.spatial_networks={};mat.Unique.spatial_networks={};mat.Task_irrelevant.spatial_networks={};
                mat.Redundancy.temporal_networks={};mat.Synergy.temporal_networks={};mat.Unique.temporal_networks={};mat.Task_irrelevant.temporal_networks={};
                combos_s=nchoosek(1:S,2);
                combos_t=[nchoosek(1:T,2);[[1:T];[1:T]]'];
                mask_s=tril(true(size(zeros(S,S))),-1);
                mask_t=tril(true(size(zeros(T,T))),-1);
                for p=1:P
                    for tsk=1:Tsk
                        IIs=[];CMIs=[];
                        for i=1:length(combos_s)
                            for ii=1:length(combos_t)
                                c1=channels(combos_t(ii,1),combos_s(i,1),:,p);
                                c2=channels(combos_t(ii,2),combos_s(i,2),:,p);
                                c12=[c1(:),c2(:)];
                                task=tasks(combos_t(ii,2),tsk,:,p);
                                if discrete
                                    cats=max(task)+1;
                                    I1=mi_model_gd(c1(:),task(:),cats,true,false);I1(I1<0)=0;
                                    I2=mi_model_gd(c2(:),task(:),cats,true,false);I2(I2<0)=0;
                                    I12=mi_model_gd(c12,task(:),cats,true,false);I12(I12<0)=0;
                                    IIs=[IIs;-((I1+I2)-I12)];
                                    [CMI I] = gcmi_ccd(c1(:), c2(:), task(:), cats);
                                    CMIs=[CMIs;CMI];
                                else
                                    I1=mi_gg(c1(:),task(:),true,false);I1(I1<0)=0;
                                    I2=mi_gg(c2,task(:),true,false);I2(I2<0)=0;
                                    I12=mi_gg(c12,task(:),true,false);I12(I12<0)=0;
                                    IIs=[IIs;-((I1+I2)-I12)];

                                    CMI = gcmi_ccc(c1(:), c2(:), task(:));
                                    CMIs=[CMIs;CMI];
                                end
                            end
                        end
                        IIs=reshape(IIs,[length(combos_t),length(combos_s)]);
                        CMIs=reshape(CMIs,[length(combos_t),length(combos_s)]);
                        Syn=IIs;Syn(Syn<0)=0;
                        Red=IIs;Red(Red>0)=0;
                        outs=[];
                        for i=1:size(Red,1)
                            A=squareform(Red(i,:));
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            outs = [outs,A(mask_s)];
                            mat.Redundancy.spatial_networks=cat(1,mat.Redundancy.spatial_networks,A);
                        end
                        outt=[];
                        for i=1:size(Red,2)
                            A=squareform(Red(1:length(combos_t)-T,i))+diag(Red((length(combos_t)-T)+1:end,i));
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            outt = [outt,[A(mask_t);diag(A)]];
                            mat.Redundancy.temporal_networks=cat(1,mat.Redundancy.temporal_networks,A);
                        end

                        II_stR=zeros(size(outs,1),size(outs,2));
                        for i=1:size(outs,1)
                            for ii=1:size(outs,2)
                                if outs(i,ii)>0 && outt(ii,i)>0
                                    II_stR(i,ii)=outs(i,ii);
                                end
                            end
                        end
                        mat.Redundancy.ST=cat(3,mat.Redundancy.ST,II_stR);

                        outs=[];
                        for i=1:size(Syn,1)
                            A=squareform(Syn(i,:));
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            outs = [outs,A(mask_s)];
                            mat.Synergy.spatial_networks=cat(1,mat.Redundancy.spatial_networks,A);
                        end
                        outt=[];
                        for i=1:size(Syn,2)
                            A=squareform(Syn(1:length(combos_t)-T,i))+diag(Syn((length(combos_t)-T)+1:end,i));
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            outt = [outt,[A(mask_t);diag(A)]];
                            mat.Synergy.temporal_networks=cat(1,mat.Synergy.temporal_networks,A);
                        end

                        II_stS=zeros(size(outs,1),size(outs,2));
                        for i=1:size(outs,1)
                            for ii=1:size(outs,2)
                                if outs(i,ii)>0 && outt(ii,i)>0
                                    II_stS(i,ii)=outs(i,ii);
                                end
                            end
                        end
                        mat.Synergy.ST=cat(3,mat.Synergy.ST,II_stS);


                        outs=[];
                        for i=1:size(CMIs,1)
                            A=squareform(CMIs(i,:));
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            outs = [outs,A(mask_s)];
                            mat.Task_irrelevant.spatial_networks=cat(1,mat.Task_irrelevant.spatial_networks,A);
                        end
                        outt=[];
                        for i=1:size(CMIs,2)
                            A=squareform(CMIs(1:length(combos_t)-T,i))+diag(CMIs((length(combos_t)-T)+1:end,i));
                            [threshold] = modified_percolation_analysis(A);
                            A(A<threshold)=0;A(A<0)=0;
                            outt = [outt,[A(mask_t);diag(A)]];
                            mat.Task_irrelevant.temporal_networks=cat(1,mat.Task_irrelevant.temporal_networks,A);
                        end

                        II_stCMI=zeros(size(outs,1),size(outs,2));
                        for i=1:size(outs,1)
                            for ii=1:size(outs,2)
                                if outs(i,ii)>0 && outt(ii,i)>0
                                    II_stCMI(i,ii)=outs(i,ii);
                                end
                            end
                        end
                        mat.Task_irrelevant.ST=cat(3,mat.Task_irrelevant.ST,II_stCMI);
                    end

                end
                mat.Redundancy.ST=reshape(mat.Redundancy.ST,[size(mat.Redundancy.ST,1),size(mat.Redundancy.ST,2),Tsks,P]);
                mat.Synergy.ST=reshape(mat.Synergy.ST,[size(mat.Synergy.ST,1),size(mat.Synergy.ST,2),Tsks,P]);
                mat.Task_irrelevant.ST=reshape(mat.Task_irrelevant.ST,[size(mat.Task_irrelevant.ST,1),size(mat.Task_irrelevant.ST,2),Tsks,P]);
                switch Comm
                    case '1'
                        [Opt_rank_S,MS,Vs]=Divisive_Louvain(mat.Redundancy.spatial_networks);
                        [Opt_rank_T,MT,Vs]=Divisive_Louvain(mat.Redundancy.temporal_networks);
                        mat.Redundancy.modular_struct_spatial=MS;
                        mat.Redundancy.modular_struct_temporal=MT;
                        if dim_rdct
                            [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Redundancy.ST,[size(mat.Redundancy.ST,1),...
                                size(mat.Redundancy.ST,2)*(size(mat.Redundancy.ST,3)*size(mat.Redundancy.ST,4))]),Opt_rank_T,Opt_rank_S,P*Tsks);
                            mat.Redundancy.Wi=Wi;
                            mat.Redundancy.Acal=Acal;
                            mat.Redundancy.Wb=Wb;
                        end

                        [Opt_rank_S,MS,Vs]=Divisive_Louvain(mat.Synergy.spatial_networks);
                        [Opt_rank_T,MT,Vs]=Divisive_Louvain(mat.Synergy.temporal_networks);
                        mat.Synergy.modular_struct_spatial=MS;
                        mat.Synergy.modular_struct_temporal=MT;
                        if dim_rdct
                            [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Synergy.ST,[size(mat.Synergy.ST,1),...
                                size(mat.Synergy.ST,2)*(size(mat.Synergy.ST,3)*size(mat.Synergy.ST,4))]),Opt_rank_T,Opt_rank_S,P*Tsks);
                            mat.Synergy.Wi=Wi;
                            mat.Synergy.Acal=Acal;
                            mat.Synergy.Wb=Wb;
                        end

                        [Opt_rank_S,MS,Vs]=Divisive_Louvain(mat.Task_irrelevant.spatial_networks);
                        [Opt_rank_T,MT,Vs]=Divisive_Louvain(mat.Task_irrelevant.temporal_networks);
                        mat.Task_irrelevant.modular_struct_spatial=MS;
                        mat.Task_irrelevant.modular_struct_temporal=MT;
                        if dim_rdct
                            [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Task_irrelevant.ST,[size(mat.Task_irrelevant.ST,1),...
                                size(mat.Task_irrelevant.ST,2)*(size(mat.Task_irrelevant.ST,3)*size(mat.Task_irrelevant.ST,4))]),Opt_rank_T,Opt_rank_S,P*Tsks);
                            mat.Task_irrelevant.Wi=Wi;
                            mat.Task_irrelevant.Acal=Acal;
                            mat.Task_irrelevant.Wb=Wb;
                        end
                    case '2'
                        [Opt_rank_S,Vs,MS]=Link_Consensus(mat.Redundancy.spatial_networks,1);
                        [Opt_rank_T,Vs,MT]=Link_Consensus(mat.Redundancy.temporal_networks,1);
                        mat.Redundancy.modular_struct_spatial=MS;
                        mat.Redundancy.modular_struct_temporal=MT;
                        if dim_rdct
                            [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Redundancy.ST,[size(mat.Redundancy.ST,1),...
                                size(mat.Redundancy.ST,2)*(size(mat.Redundancy.ST,3)*size(mat.Redundancy.ST,4))]),Opt_rank_T,Opt_rank_S,P*Tsks);
                            mat.Redundancy.Wi=Wi;
                            mat.Redundancy.Acal=Acal;
                            mat.Redundancy.Wb=Wb;
                        end

                        [Opt_rank_S,Vs,MS]=Link_Consensus(mat.Synergy.spatial_networks,1);
                        [Opt_rank_T,Vs,MT]=Link_Consensus(mat.Synergy.temporal_networks,1);
                        mat.Synergy.modular_struct_spatial=MS;
                        mat.Synergy.modular_struct_temporal=MT;
                        if dim_rdct
                            [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Synergy.ST,[size(mat.Synergy.ST,1),...
                                size(mat.Synergy.ST,2)*(size(mat.Synergy.ST,3)*size(mat.Synergy.ST,4))]),Opt_rank_T,Opt_rank_S,P*Tsks);
                            mat.Synergy.Wi=Wi;
                            mat.Synergy.Acal=Acal;
                            mat.Synergy.Wb=Wb;
                        end

                        [Opt_rank_S,Vs,MS]=Link_Consensus(mat.Task_irrelevant.spatial_networks,1);
                        [Opt_rank_T,Vs,MT]=Link_Consensus(mat.Task_irrelevant.temporal_networks,1);
                        mat.Task_irrelevant.modular_struct_spatial=MS;
                        mat.Task_irrelevant.modular_struct_temporal=MT;
                        if dim_rdct
                            [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Task_irrelevant.ST,[size(mat.Task_irrelevant.ST,1),...
                                size(mat.Task_irrelevant.ST,2)*(size(mat.Task_irrelevant.ST,3)*size(mat.Task_irrelevant.ST,4))]),Opt_rank_T,Opt_rank_S,P*Tsks);
                            mat.Task_irrelevant.Wi=Wi;
                            mat.Task_irrelevant.Acal=Acal;
                            mat.Task_irrelevant.Wb=Wb;
                        end
                end

                
        end

    case 'PID'
        switch ST
            case 'spatial'
                mat=struct;
                mat.Redundancy.spatial=[];mat.Synergy.spatial=[];mat.Unique.spatial=[];
                mat.Redundancy.spatial_norm=[];mat.Synergy.spatial_norm=[];mat.Unique.spatial_norm=[];
                mat.Redundancy.networks={};mat.Synergy.networks={};mat.Unique.networks={};
                combos_s=nchoosek(1:S,2);
                mask=tril(true(size(zeros(S,S))),-1);
                for p=1:P

                    
                    for ts=1:Trls
                        for task=1:Tsks
                            pids=[];
                            for i=1:length(combos_s)
                                [r,s,uy,uz]=Gaussian_PID(channels(:,combos_s(i,1),ts,p), channels(:,combos_s(i,2),ts,p),tasks(:,task,ts,p));
                                pids=[pids;[r,s,uy,uz]];
                            end
                            Ar=squareform(pids(:,1));
                            [threshold] = modified_percolation_analysis(Ar);
                            Ar(Ar<threshold)=0;Ar(Ar<0)=0;
                            mat.Redundancy.spatial = [mat.Redundancy.spatial,Ar(mask)];
                            mat.Redundancy.networks=cat(1,mat.Redundancy.networks,Ar);

                            As=squareform(pids(:,2));
                            [threshold] = modified_percolation_analysis(As);
                            As(As<threshold)=0;As(As<0)=0;
                            mat.Synergy.spatial = [mat.Synergy.spatial,A(mask)];
                            mat.Synergy.networks=cat(1,mat.Synergy.networks,As);

                            Auy=squareform(pids(:,3));
                            [threshold] = modified_percolation_analysis(Auy);
                            Auy(Auy<threshold)=0;Auy(Auy<0)=0;
                            Auz=squareform(pids(:,4));
                            [threshold] = modified_percolation_analysis(Auz);
                            Auz(Auz<threshold)=0;Auz(Auz<0)=0;

                            mat.Unique.spatial = [mat.Unique.spatial,[Auy(mask);Auz(mask)]];
                            mat.Unique.networks=cat(1,mat.Synergy.networks,Auy,Auz);

                            jmi=sum(cat(3,Ar,As,Auy,Auz),3);
                            Ar=Ar./jmi;Ar(isnan(Ar))=0;mat.Redundancy.spatial_norm = [mat.Redundancy.spatial_norm,Ar(mask)];
                            As=As./jmi;As(isnan(As))=0;mat.Synergy.spatial_norm = [mat.Synergy.spatial_norm,As(mask)];
                            Auy=Auy./jmi;Auy(isnan(Auy))=0;
                            Auz=Auz./jmi;Auz(isnan(Auz))=0;mat.Unique.spatial_norm = [mat.Unique.spatial_norm,[Auy(mask);Auz(mask)]];

                        end
                    end
                end
                switch Comm
                    case '1'
                        [Opt_rankR,MR,Vs]=Divisive_Louvain(mat.Redundancy.networks);
                        [Opt_rankS,MS,Vs]=Divisive_Louvain(mat.Synergy.networks);
                        [Opt_rankU,MU,Vs]=Divisive_Louvain(mat.Unique.networks);
                    case '2'
                        [Opt_rankR,Vs,MR]=Link_Consensus(mat.Redundancy.networks,1);
                        [Opt_rankS,Vs,MS]=Link_Consensus(mat.Synergy.networks,1);
                        [Opt_rankU,Vs,MU]=Link_Consensus(mat.Unique.networks,1);
                end
                mat.Redundancy.modular_struct=MR;
                mat.Synergy.modular_struct=MS;
                mat.Unique.modular_struct=MU;
                if dim_rdct
                    [W,H] = opnmf(mat.Redundancy.spatial_norm,Opt_rankR);
                    mat.Redundancy.W=W;
                    mat.Redundancy.H=H;

                    [W,H] = opnmf(mat.Synergy.spatial_norm,Opt_rankS);
                    mat.Synergy.W=W;
                    mat.Synergy.H=H;

                    [W,H] = opnmf(mat.Unique.spatial_norm,Opt_rankU);
                    mat.Synergy.W=W;
                    mat.Synergy.H=H;
                end
                mat.Redundancy.spatial=reshape(mat.Redundancy.spatial,[size(mat.Redundancy.spatial,1),Tsks,Trls,P]);
                mat.Redundancy.spatial=reshape(mat.Redundancy.spatial_norm,[size(mat.Redundancy.spatial_norm,1),Tsks,Trls,P]);
                mat.Synergy.spatial=reshape(mat.Synergy.spatial,[size(mat.Synergy.spatial,1),Tsks,Trls,P]);
                mat.Synergy.spatial=reshape(mat.Synergy.spatial_norm,[size(mat.Synergy.spatial_norm,1),Tsks,Trls,P]);
                mat.Unique.spatial=reshape(mat.Unique.spatial,[size(mat.Unique.spatial,1),Tsks,Trls,P]);
                mat.Unique.spatial=reshape(mat.Unique.spatial_norm,[size(mat.Unique.spatial_norm,1),Tsks,Trls,P]);
            case 'space-time'
                combos_s=nchoosek(1:S,2);
                combos_t=[nchoosek(1:T,2);[[1:T];[1:T]]'];
                mask_s=tril(true(size(zeros(S,S))),-1);
                mask_t=tril(true(size(zeros(T,T))),-1);
                mat=struct;
                mat.Redundancy.spacetime=[];mat.Synergy.spacetime=[];mat.Unique.spacetime=[];
                mat.Redundancy.spacetime_norm=[];mat.Synergy.spacetime_norm=[];mat.Unique.spacetime_norm=[];
                mat.Redundancy.spatial_networks={};mat.Synergy.spatial_networks={};mat.Unique.spatial_networks={};
                mat.Redundancy.temporal_networks={};mat.Synergy.temporal_networks={};mat.Unique.temporal_networks={};
                for p=1:P
                    for task=1:Tsks
                        pids=[];
                        for i=1:length(combos_s)
                            for ii=1:length(combos_t)
                                t1=channels(combos_t(ii,1),combos_s(i,1),:,p);
                                t2=channels(combos_t(ii,2),combos_s(i,2),:,p);
                                tsk=tasks(combos_t(ii,2),task,:,p);   
                                [r,s,uy,uz]=Gaussian_PID(t1(:), t2(:),tsk);
                                pids=[pids;[r,s,uy,uz]];


                            end
                        end
                        pids=permute(reshape(pids,[4,length(combos_t),length(combos_s)]),[2,3,1]);

                        Atr={};Asr={};r_s=[];r_t=[];
                        for i=1:size(pids(:,:,1),1)
                            asr=squareform(pids(i,:,1));
                            [threshold] = modified_percolation_analysis(asr);
                            asr(asr<threshold)=0;asr(asr<0)=0;
                            Asr=cat(1,Asr,asr);
                            r_s=[r_s,asr(mask_s)];
                        end
                        mat.Redundancy.spatial_networks=cat(2,mat.Redundancy.spatial_networks,Asr);
                        for i=1:size(pids(:,:,1),2)
                            atr=squareform(pids(1:(length(combos_t)-T),i,1))+diag(pids((length(combos_t)-T)+1:end,i,1));
                            [threshold] = modified_percolation_analysis(atr);
                            atr(atr<threshold)=0;atr(atr<0)=0;
                            Atr=cat(1,Atr,atr);
                            r_t=[r_t;[atr(mask_t);diag(atr)]];
                        end
                        mat.Redundancy.temporal_networks=cat(2,mat.Redundancy.temporal_networks,Atr);

                        r_st=zeros(size(r_s,1),size(r_s,2));
                        for i=1:size(r_s,1)
                            for ii=1:size(r_s,2)
                                if r_s(i,ii)>0 && r_t(ii,i)>0
                                    r_st(i,ii)=r_s(i,ii);
                                end
                            end
                        end
                        mat.Redundancy.spacetime=cat(3,mat.Redundancy.spacetime,r_st);
                        

                        Ats={};Ass={};s_s=[];s_t=[];
                        for i=1:size(pids(:,:,2),1)
                            ass=squareform(pids(i,:,2));
                            [threshold] = modified_percolation_analysis(ass);
                            ass(ass<threshold)=0;ass(ass<0)=0;
                            Ass=cat(1,Ass,ass);
                            s_s=[s_s,ass(mask_s)];
                        end
                        mat.Synergy.spatial_networks=cat(2,mat.Synergy.spatial_networks,Ass);
                        for i=1:size(pids(:,:,2),2)
                            ats=squareform(pids(1:(length(combos_t)-T),i,2))+diag(pids((length(combos_t)-T)+1:end,i,2));
                            [threshold] = modified_percolation_analysis(ats);
                            ats(ats<threshold)=0;ats(ats<0)=0;
                            Ats=cat(1,Ats,ats);
                            s_t=[s_t;[ats(mask_t);diag(ats)]];
                        end
                        mat.Synergy.temporal_networks=cat(2,mat.Synergy.temporal_networks,Ats);

                        s_st=zeros(size(s_s,1),size(s_s,2));
                        for i=1:size(s_s,1)
                            for ii=1:size(s_s,2)
                                if s_s(i,ii)>0 && s_t(ii,i)>0
                                    s_st(i,ii)=s_s(i,ii);
                                end
                            end
                        end
                        mat.Synergy.spacetime=cat(3,mat.Synergy.spacetime,s_st);

                        Atuyz={};Asuyz={};uyz_s=[];uyz_t=[];
                        for i=1:size(pids(:,:,3:4),1)
                            asuy=squareform(pids(i,:,3));
                            [threshold] = modified_percolation_analysis(asuy);
                            asuy(asuy<threshold)=0;asuy(asuy<0)=0;
                            asuz=squareform(pids(i,:,4));
                            [threshold] = modified_percolation_analysis(asuz);
                            asuz(asuz<threshold)=0;asuz(asuz<0)=0;

                            Asuyz=cat(1,Asuyz,asuy,asuz);
                            uyz_s=[uyz_s,[asuy(mask_s);asuz(mask_s)]];
                        end
                        mat.Unique.spatial_networks=cat(2,mat.Unique.spatial_networks,Asuyz);
                        for i=1:size(pids(:,:,2),2)
                            atuy=squareform(pids(1:(length(combos_t)-T),i,3))+diag(pids((length(combos_t)-T)+1:end,i,3));
                            [threshold] = modified_percolation_analysis(atuy);
                            atuy(atuy<threshold)=0;atuy(atuy<0)=0;
                            atuz=squareform(pids(1:(length(combos_t)-T),i,4))+diag(pids((length(combos_t)-T)+1:end,i,4));
                            [threshold] = modified_percolation_analysis(atuz);
                            atuz(atuz<threshold)=0;atuz(atuz<0)=0;

                            Atuyz=cat(1,Atuyz,atuy,atuz);
                            uyz_t=[uyz_t;[[uyts(mask_t);diag(uyts)];[uzts(mask_t);diag(uzts)]]];
                        end
                        mat.Unique.temporal_networks=cat(2,mat.Unique.temporal_networks,Atuyz);

                        uyz_st=zeros(size(uyz_s,1),size(uyz_s,2));
                        for i=1:size(uyz_s,1)
                            for ii=1:size(uyz_s,2)
                                if uyz_s(i,ii)>0 && uyz_t(ii,i)>0
                                    uyz_st(i,ii)=uyz_s(i,ii);
                                end
                            end
                        end
                        mat.Unique.spacetime=cat(3,mat.Unique.spacetime,uyz_st);
                        jmi_st=sum(cat(3,r_st,s_st,uyz_st(1:length(combos_t),:),uyz_st(length(combos_t)+1:end,:)),3);
                        rnorm=r_st./jmi_st;rnorm(isnan(rnorm))=0;
                        mat.Redundancy.spacetime_norm=cat(3,mat.Redundancy.spacetime_norm,rnorm);

                        snorm=s_st./jmi_st;snorm(isnan(snorm))=0;
                        mat.Synergy.spacetime_norm=cat(3,mat.Synergy.spacetime_norm,snorm);

                        uyznorm=[uyz_st(1:length(combos_t),:)./jmi_st;uyz_st(length(combos_t)+1:end,:)./jmi_st];uyznorm(isnan(uyznorm))=0;
                        mat.Unique.spacetime_norm=cat(3,mat.Unique.spacetime_norm,uyznorm);
                    end
                end
                switch Comm
                    case '1'
                        [Opt_rank_SR,MSR,Vs]=Divisive_Louvain(mat.Redundancy.spatial_networks);
                        [Opt_rank_TR,MTR,Vs]=Divisive_Louvain(mat.Redundancy.temporal_networks);
                        [Opt_rank_SS,MSS,Vs]=Divisive_Louvain(mat.Synergy.spatial_networks);
                        [Opt_rank_TS,MTS,Vs]=Divisive_Louvain(mat.Synergy.temporal_networks);
                        [Opt_rank_SU,MSU,Vs]=Divisive_Louvain(mat.Unique.spatial_networks);
                        [Opt_rank_TU,MTU,Vs]=Divisive_Louvain(mat.Unique.temporal_networks);
                    case '2'
                        [Opt_rank_SR,Vs,MSR]=Link_Consensus(mat.Redundancy.spatial_networks,1);
                        [Opt_rank_TR,Vs,MTR]=Link_Consensus(mat.Redundancy.temporal_networks,1);
                        [Opt_rank_SS,Vs,MSS]=Link_Consensus(mat.Synergy.spatial_networks,1);
                        [Opt_rank_TS,Vs,MTS]=Link_Consensus(mat.Synergy.temporal_networks,1);
                        [Opt_rank_SU,Vs,MSU]=Link_Consensus(mat.Unique.spatial_networks,1);
                        [Opt_rank_TU,Vs,MTU]=Link_Consensus(mat.Unique.temporal_networks,1);
                end
                mat.Redundancy.spatial_modular_struct=MSR;mat.Synergy.spatial_modular_struct=MSS;mat.Unique.spatial_modular_struct=MSU;
                mat.Redundancy.temporal_modular_struct=MTR;mat.Synergy.temporal_modular_struct=MTS;mat.Unique.temporal_modular_struct=MTU;
                if dim_rdct
                    [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Redundancy.spacetime_norm,[size(mat.Redundancy.spacetime_norm,1),...
                        size(mat.Redundancy.spacetime_norm,2)*size(mat.Redundancy.spacetime_norm,3)]),Opt_rank_TR,Opt_rank_SR,Tsk*P);
                    mat.Redundancy.Wi=Wi;
                    mat.Redundancy.Acal=Acal;
                    mat.Redundancy.Wb=Wb;

                    [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Synergy.spacetime_norm,[size(mat.Synergy.spacetime_norm,1),...
                        size(mat.Synergy.spacetime_norm,2)*size(mat.Synergy.spacetime_norm,3)]),Opt_rank_TS,Opt_rank_SS,Tsk*P);
                    mat.Synergy.Wi=Wi;
                    mat.Synergy.Acal=Acal;
                    mat.Synergy.Wb=Wb;

                    [Wi,Acal,Wb,VAF,E2]=sNM3F_basic(reshape(mat.Unique.spacetime_norm,[size(mat.Unique.spacetime_norm,1),...
                        size(mat.Unique.spacetime_norm,2)*size(mat.Unique.spacetime_norm,3)]),Opt_rank_TS,Opt_rank_SS,Tsk*P);
                    mat.Unique.Wi=Wi;
                    mat.Unique.Acal=Acal;
                    mat.Unique.Wb=Wb;
                end
                mat.Redundancy.spatial=reshape(mat.Redundancy.spatial,[size(mat.Redundancy.spatial,1),size(mat.Redundancy.spatial,2),Tsks,P]);
                mat.Redundancy.spatial=reshape(mat.Redundancy.spatial_norm,[size(mat.Redundancy.spatial_norm,1),size(mat.Redundancy.spatial_norm,2),Tsks,P]);
                mat.Synergy.spatial=reshape(mat.Synergy.spatial,[size(mat.Synergy.spatial,1),size(mat.Synergy.spatial,2),Tsks,P]);
                mat.Synergy.spatial=reshape(mat.Synergy.spatial_norm,[size(mat.Synergy.spatial_norm,1),size(mat.Synergy.spatial_norm,2),Tsks,P]);
                mat.Unique.spatial=reshape(mat.Unique.spatial,[size(mat.Unique.spatial,1),size(mat.Unique.spatial,2),Tsks,P]);
                mat.Unique.spatial=reshape(mat.Unique.spatial_norm,[size(mat.Unique.spatial_norm,1),size(mat.Unique.spatial_norm,2),Tsks,P]);

        end




end

if NICF
    switch Info
        case 'MI'
            switch ST
                case 'spatial'
                    acals=reshape(permute(reshape(mat.H,[max(mat.modular_struct),Trls,P]),[2,3,1]),[Trls*P,max(mat.modular_struct)]);
                case 'spacetime'
                    acals=reshape(permute(reshape(cat(3,mat.Acal{:}),size(mat.Acal{1},1),size(mat.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Acal{1},1)*size(mat.Acal{1},2)*Tsk]);
            end
            if 'perms'

            else
                perms=100;
            end
            if 'p-value'

            else
                p_value=0.05;
            end
            if numel(unique(clinical_score))<=10

                [Sf,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals,clinical_scores,perms,p_value,true,[]);
            else
                [Sf,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals,clinical_scores,perms,p_value,[],[]);
            end
            mat.NICF.Sf=Sf;
            if 'sigma'

            else
                sigma=2;
            end
            A={};
            combos=[nchoosek(1:length(Sf),2);[1:length(Sf);1:length(Sf)]'];
            for i=1:length(combos)
                a=RBF(acals(:,combos(i,1)),acals(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;A=cat(2,A,a);
            end

            if 'multiscale'
                if 'max_depth'
                else
                    max_depth=10;
                end
                result_tree = recursive_Divisive_Clustering(A, max_depth);
                mat.NICF.cluster_tree=result_tree;
            else
                [Opt_rank,M,Vs]=Divisive_Louvain(A);
                mat.NICF.cluster_struct=M;
                mat.NICF.comembership_matrix=Vs;
            end
                

        case 'II'
            switch ST
                case 'spatial'
                    acals_R=reshape(permute(reshape(mat.Redundancy.H,[max(mat.Redundancy.modular_struct),Tsks,Trls,P]),[2,3,1]),[Trls*P,max(mat.Redundancy.modular_struct)*Tsks]);
                    acals_S=reshape(permute(reshape(mat.Synergy.H,[max(mat.Synergy.modular_struct),Tsks,Trls,P]),[2,3,1]),[Trls*P,max(mat.Synergy.modular_struct)*Tsks]);
                    acals_CMI=reshape(permute(reshape(mat.Task_irrelevant.H,[max(mat.Task_irrelevant.modular_struct),Tsks,Trls,P]),[2,3,1]),[Trls*P,max(mat.Task_irrelevant.modular_struct)*Tsks]);
                case 'spacetime'
                    acals_R=reshape(permute(reshape(cat(3,mat.Redundancy.Acal{:}),size(mat.Redundancy.Acal{1},1),size(mat.Redundancy.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Redundancy.Acal{1},1)*size(mat.Redundancy.Acal{1},2)*Tsk]);
                    acals_S=reshape(permute(reshape(cat(3,mat.Synergy.Acal{:}),size(mat.Synergy.Acal{1},1),size(mat.Synergy.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Synergy.Acal{1},1)*size(mat.Synergy.Acal{1},2)*Tsk]);
                    acals_CMI=reshape(permute(reshape(cat(3,mat.Task_irrelevant.Acal{:}),size(mat.Task_irrelevant.Acal{1},1),size(mat.Task_irrelevant.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Task_irrelevant.Acal{1},1)*size(mat.Task_irrelevant.Acal{1},2)*Tsk]);
            end
            if 'perms'

            else
                perms=100;
            end
            if 'p-value'

            else
                p_value=0.05;
            end
            if numel(unique(clinical_score))<=10

                [Sf_R,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_R,clinical_scores,perms,p_value,true,[]);
                [Sf_S,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_S,clinical_scores,perms,p_value,true,[]);
                [Sf_CMI,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_CMI,clinical_scores,perms,p_value,true,[]);
            else
                [Sf_R,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_R,clinical_scores,perms,p_value,[],[]);
                [Sf_S,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_S,clinical_scores,perms,p_value,[],[]);
                [Sf_CMI,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_CMI,clinical_scores,perms,p_value,[],[]);
            end
            mat.Redundancy.NICF.Sf=Sf_R;mat.Synergy.NICF.Sf=Sf_S;mat.Task_irrelevant.NICF.Sf=Sf_CMI;
            if 'sigma'

            else
                sigma=2;
            end
            AR={};
            combos=[nchoosek(1:length(Sf_R),2);[1:length(Sf_R);1:length(Sf_R)]'];
            for i=1:length(combos)
                a=RBF(acals_R(:,combos(i,1)),acals_R(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;AR=cat(2,AR,a);
            end

            AS={};
            combos=[nchoosek(1:length(Sf_S),2);[1:length(Sf_S);1:length(Sf_S)]'];
            for i=1:length(combos)
                a=RBF(acals_S(:,combos(i,1)),acals_S(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;AS=cat(2,AS,a);
            end

            ACMI={};
            combos=[nchoosek(1:length(Sf_CMI),2);[1:length(Sf_CMI);1:length(Sf_CMI)]'];
            for i=1:length(combos)
                a=RBF(acals_CMI(:,combos(i,1)),acals_CMI(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;ACMI=cat(2,ACMI,a);
            end

            if 'multiscale'
                if 'max_depth'
                else
                    max_depth=10;
                end
                result_tree = recursive_Divisive_Clustering(AR, max_depth);
                mat.Redundancy.NICF.cluster_tree=result_tree;

                result_tree = recursive_Divisive_Clustering(AS, max_depth);
                mat.Synergy.NICF.cluster_tree=result_tree;

                result_tree = recursive_Divisive_Clustering(ACMI, max_depth);
                mat.Task_irrelevant.NICF.cluster_tree=result_tree;
            else
                [Opt_rank,M,Vs]=Divisive_Louvain(AR);
                mat.Redundancy.NICF.cluster_struct=M;
                mat.Redundancy.NICF.comembership_matrix=Vs;

                [Opt_rank,M,Vs]=Divisive_Louvain(AS);
                mat.Synergy.NICF.cluster_struct=M;
                mat.Synergy.NICF.comembership_matrix=Vs;

                [Opt_rank,M,Vs]=Divisive_Louvain(ACMI);
                mat.Task_irrelevant.NICF.cluster_struct=M;
                mat.Task_irrelevant.NICF.comembership_matrix=Vs;
            end

        case 'PID'
            switch ST
                case 'spatial'
                    acals_R=reshape(permute(reshape(mat.Redundancy.H,[max(mat.Redundancy.modular_struct),Tsks,Trls,P]),[2,3,1]),[Trls*P,max(mat.Redundancy.modular_struct)*Tsks]);
                    acals_S=reshape(permute(reshape(mat.Synergy.H,[max(mat.Synergy.modular_struct),Tsks,Trls,P]),[2,3,1]),[Trls*P,max(mat.Synergy.modular_struct)*Tsks]);
                    acals_U=reshape(permute(reshape(mat.Unique.H,[max(mat.Unique.modular_struct),Tsks,Trls,P]),[2,3,1]),[Trls*P,max(mat.Unique.modular_struct)*Tsks]);
                case 'spacetime'
                    acals_R=reshape(permute(reshape(cat(3,mat.Redundancy.Acal{:}),size(mat.Redundancy.Acal{1},1),size(mat.Redundancy.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Redundancy.Acal{1},1)*size(mat.Redundancy.Acal{1},2)*Tsk]);
                    acals_S=reshape(permute(reshape(cat(3,mat.Synergy.Acal{:}),size(mat.Synergy.Acal{1},1),size(mat.Synergy.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Synergy.Acal{1},1)*size(mat.Synergy.Acal{1},2)*Tsk]);
                    acals_U=reshape(permute(reshape(cat(3,mat.Unique.Acal{:}),size(mat.Unique.Acal{1},1),size(mat.Unique.Acal{1},2),Tsk,P),[4,1,2,3]),[P,size(mat.Unique.Acal{1},1)*size(mat.Unique.Acal{1},2)*Tsk]);
            end
            if 'perms'

            else
                perms=100;
            end
            if 'p-value'

            else
                p_value=0.05;
            end
            if numel(unique(clinical_score))<=10

                [Sf_R,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_R,clinical_scores,perms,p_value,true,[]);
                [Sf_S,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_S,clinical_scores,perms,p_value,true,[]);
                [Sf_U,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_U,clinical_scores,perms,p_value,true,[]);
            else
                [Sf_R,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_R,clinical_scores,perms,p_value,[],[]);
                [Sf_S,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_S,clinical_scores,perms,p_value,[],[]);
                [Sf_U,MI_Fy,MI_FF,CMI_FFy] = mRMR_SFBS(acals_U,clinical_scores,perms,p_value,[],[]);
            end
            mat.Redundancy.NICF.Sf=Sf_R;mat.Synergy.NICF.Sf=Sf_S;mat.Unique.NICF.Sf=Sf_U;
            if 'sigma'

            else
                sigma=2;
            end
            AR={};
            combos=[nchoosek(1:length(Sf_R),2);[1:length(Sf_R);1:length(Sf_R)]'];
            for i=1:length(combos)
                a=RBF(acals_R(:,combos(i,1)),acals_R(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;AR=cat(2,AR,a);
            end

            AS={};
            combos=[nchoosek(1:length(Sf_S),2);[1:length(Sf_S);1:length(Sf_S)]'];
            for i=1:length(combos)
                a=RBF(acals_S(:,combos(i,1)),acals_S(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;AS=cat(2,AS,a);
            end

            AU={};
            combos=[nchoosek(1:length(Sf_U),2);[1:length(Sf_U);1:length(Sf_U)]'];
            for i=1:length(combos)
                a=RBF(acals_U(:,combos(i,1)),acals_U(combos(i,2)),sigma);
                [threshold] = modified_percolation_analysis(a);
                a(a<threshold)=0;AU=cat(2,AU,a);
            end

            if 'multiscale'
                if 'max_depth'
                else
                    max_depth=10;
                end
                result_tree = recursive_Divisive_Clustering(AR, max_depth);
                mat.Redundancy.NICF.cluster_tree=result_tree;

                result_tree = recursive_Divisive_Clustering(AS, max_depth);
                mat.Synergy.NICF.cluster_tree=result_tree;

                result_tree = recursive_Divisive_Clustering(AU, max_depth);
                mat.Unique.NICF.cluster_tree=result_tree;
            else
                [Opt_rank,M,Vs]=Divisive_Louvain(AR);
                mat.Redundancy.NICF.cluster_struct=M;
                mat.Redundancy.NICF.comembership_matrix=Vs;

                [Opt_rank,M,Vs]=Divisive_Louvain(AS);
                mat.Synergy.NICF.cluster_struct=M;
                mat.Synergy.NICF.comembership_matrix=Vs;

                [Opt_rank,M,Vs]=Divisive_Louvain(AU);
                mat.Unique.NICF.cluster_struct=M;
                mat.Unique.NICF.comembership_matrix=Vs;
            end
    end

end






















end