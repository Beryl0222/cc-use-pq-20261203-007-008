import type {Problem, SolveRules} from '../domain/problem.js';
import {readProblem, readRules} from '../domain/problem.js';
import {digest, canonical, hashField} from '../artifact/canonical.js';
import {
  compareId,distinct,dot,id,integer,list,maximum,need,oneOf,quantity,record,sum,vector,
} from '../domain/validate.js';
import {balance, type Balance} from '../numeric/balance.js';
import {featureAdjoint, linearRules, type LinearRules} from '../numeric/adjoint.js';
import {prepare, type Kernel} from '../support/prepare.js';

/** One measured arc mass at one station, plus its provenance. */
export interface StationObservation {
  arc: string;
  value: number;
  weight: number;
  source: string;
  future: boolean;
  phase: 'train'|'test'|'none';
  /** Common feature coordinates the arc actually varies with. */
  coordinates: number[];
}

interface StationSpec {
  name: string;
  problem: Problem;
  /** Feature names in the station's own recording vocabulary. */
  labels: string[];
  /** Local label position -> common coordinate. */
  canonical: number[];
  observations: StationObservation[];
  usable: StationObservation[];
  excluded: {arc:string;reason:string}[];
  infeasible: boolean;
  coordinatesOf: Map<string,number[]>;
}

interface SourceGroup {
  source: string;
  stations: string[];
  independent: boolean;
  future: boolean;
  present: boolean;
  /** Sources that may not be used for fitting or for announced evidence. */
  quarantine: 'mixed-horizon'|null;
  held: boolean;
  weight: number;
  phase: 'train'|'test'|'none';
}

interface Settings {
  features: string[];
  commonInitial: number[];
  localInitial: number[][];
  low: number[];
  high: number[];
  localBound: number;
  ridge: number;
  localRidge: number;
  dominance: number;
  minimumStations: number;
  evidenceTolerance: number;
  step: number;
  tolerance: number;
  rounds: number;
  evaluations: number;
  linear: LinearRules;
  forcedLocal: string[];
  shareable: boolean[];
  reason: string[];
  groups: SourceGroup[];
  change: {
    station: string;
    feature: string;
    kind: 'local'|'common';
    delta: number;
    probe: number;
  } | null;
}

export interface StationModel {
  common: number[];
  local: number[][];
}

interface Point {
  state: 'ok'|'infeasible'|'budget'|'numeric';
  kernel: Kernel | null;
  output: Balance | null;
  observations: StationObservation[];
  gradient: number[] | null;
}

interface Evaluation {
  points: Point[];
  error: number;
  complete: boolean;
  cause: string | null;
}

const requestKeys = ['stations','coefficients','low','high','local','localBound',
  'minimumStations','ridge','localRidge','dominance','evidenceTolerance','step',
  'tolerance','rounds','evaluations','linear','holdout','change','solve'] as const;
const stateKeys = ['fingerprint','rounds','common','local','digest'] as const;

function featureMap(raw: unknown, labels: string[]): string[] {
  if (raw === undefined) return labels.slice();
  need(raw !== null && typeof raw === 'object' && !Array.isArray(raw),'特征口径必须是对象');
  const item = raw as Record<string, unknown>;
  for (const key of Object.keys(item)) need(labels.includes(key),'特征口径包含未登记特征：' + key);
  const mapped = labels.map(label => Object.hasOwn(item,label) ? id(item[label],'口径') : label);
  need(new Set(mapped).size === mapped.length,'同一场站的特征口径重复');
  return mapped;
}

function readObservation(value: unknown, station: string, index: number, arcs: Set<string>) {
  const d = record(value,['arc','value','weight'],['source','future'],'观测');
  const arc = id(d.arc,'观测边');
  need(arcs.has(arc),'观测边未在本场站登记');
  const future = d.future === undefined ? false : d.future;
  need(typeof future === 'boolean','未来标记须为布尔值');
  return {
    arc,
    value: quantity(d.value,0,1e6,'观测货量'),
    weight: quantity(d.weight,1e-8,1e4,'观测权重'),
    source: d.source === undefined ? station + '.' + index : id(d.source,'观测来源'),
    future,
    phase: 'train' as const,
    coordinates: [] as number[],
  };
}

function parse(raw: unknown) {
  const d = record(raw,['stations'],requestKeys,'跨站拟合请求');
  const entries = list(d.stations,1,16,'场站',value => {
    const row = record(value,['name','problem'],['observations','features'],'场站');
    const name = id(row.name,'场站');
    const problem = readProblem(row.problem);
    const labels = problem.features;
    const canonicalLabels = featureMap(row.features,labels);
    const arcs = new Set(problem.arcs.map(edge => edge.id));
    const observations = list(row.observations ?? [],0,3000,'场站观测',(obs,i) =>
      readObservation(obs,name,i,arcs));
    const base = prepare(problem);
    const excluded: {arc:string;reason:string}[] = [];
    let usable = observations;
    if (base.state === 'feasible') {
      const active = new Set(base.kernel.support.active.map(edge => edge.original));
      const offsets = new Map(problem.arcs.map((edge,i) => [edge.id,i]));
      usable = observations.filter(obs => {
        const offset = offsets.get(obs.arc)!;
        if (!active.has(offset) && obs.value > 0) {
          excluded.push({arc:obs.arc,reason:'structural-zero'});
          return false;
        }
        return true;
      });
    }
    return {name,problem,labels,canonicalLabels,observations,usable,excluded,
      infeasible:base.state === 'infeasible'};
  });
  distinct(entries,row => row.name,'场站');
  const names = [...new Set(entries.flatMap(row => row.canonicalLabels))].sort(compareId);
  need(names.length > 0,'没有可拟合的代价特征');
  const index = new Map(names.map((name,i) => [name,i]));
  const specs: StationSpec[] = entries.map(row => {
    const canonical = row.canonicalLabels.map(name => index.get(name)!);
    const coordinatesOf = new Map<string,number[]>();
    for (const arc of row.problem.arcs) {
      coordinatesOf.set(arc.id,[...new Set(arc.feature.flatMap((value,k) =>
        value === 0 ? [] : [canonical[k]]))]);
    }
    return {...row,canonical,coordinatesOf,
      observations:row.observations as StationObservation[]};
  });
  specs.sort((a,b) => compareId(a.name,b.name));
  const size = names.length;
  const commonInitial = vector(d.coefficients ?? Array(size).fill(0),size,-100,100,'初始公共系数');
  const low = vector(d.low ?? Array(size).fill(-20),size,-100,100,'公共下界');
  const high = vector(d.high ?? Array(size).fill(20),size,-100,100,'公共上界');
  need(commonInitial.every((v,i) => low[i] <= v && v <= high[i]),'初始公共系数不在许可范围');
  const forcedLocal = distinct(list(d.local ?? [],0,size,'地方特征',value => {
    const name = id(value,'地方特征');
    need(index.has(name),'地方特征未登记');
    return name;
  }),value => value,'地方特征');
  const localBound = quantity(d.localBound ?? 10,0,100,'地方偏移界限');
  const localInitial = specs.map(row => row.labels.map((_,k) =>
    row.problem.coefficients[k] - commonInitial[row.canonical[k]]));
  const settings: Settings = {
    features:names,commonInitial,localInitial,low,high,localBound,
    ridge:quantity(d.ridge ?? 0,0,100,'公共正则'),
    localRidge:quantity(d.localRidge ?? .1,0,100,'地方正则'),
    dominance:quantity(d.dominance ?? .75,0,1,'来源集中上限'),
    minimumStations:integer(d.minimumStations ?? 2,2,16,'共同证据场站数'),
    evidenceTolerance:quantity(d.evidenceTolerance ?? 1e-6,0,1e6,'证据阈值'),
    step:quantity(d.step ?? 1,1e-5,100,'初始步长'),
    tolerance:quantity(d.tolerance ?? 1e-6,1e-12,.1,'拟合公差'),
    rounds:integer(d.rounds ?? 30,0,300,'轮数'),
    evaluations:integer(d.evaluations ?? 300,1,3000,'独立求解次数'),
    linear:linearRules(d.linear ?? {}),
    forcedLocal,shareable:[],reason:[],groups:[],change:null,
  };
  const sources = [...new Set(specs.flatMap(row => row.usable.map(obs => obs.source)))]
    .sort(compareId);
  const holdout = d.holdout === undefined ? {} : record(d.holdout,[],['sources','fraction','seed'],'保留批次');
  const fraction = quantity(holdout.fraction ?? 0,0,.95,'保留比例');
  const seed = holdout.seed === undefined ? 'holdout' : id(holdout.seed,'保留种子');
  const declared = list(holdout.sources ?? [],0,400,'保留来源',value => id(value,'来源'));
  need(declared.every(source => sources.includes(source)),'保留来源没有任何观测');
  const chosen = new Set(declared);
  if (fraction > 0) {
    for (const source of sources) {
      if (!chosen.has(source) &&
        parseInt(digest({seed,source}).slice(0,8),16) / 0x1_0000_0000 < fraction) {
        chosen.add(source);
      }
    }
  }
  const groups: SourceGroup[] = sources.map(source => {
    const copies = specs.flatMap(row => row.usable.filter(v => v.source === source)
      .map(v => ({station:row.name,value:v})));
    const stations = [...new Set(copies.map(v => v.station))].sort(compareId);
    const future = copies.some(v => v.value.future);
    const present = copies.some(v => !v.value.future);
    const quarantine = future && present ? 'mixed-horizon' : null;
    const held = chosen.has(source);
    const independent = stations.length === 1;
    return {
      source,stations,independent,future,present,quarantine,held,
      weight:sum(copies.map(v => v.value.weight)),
      phase:quarantine ? 'none' : future ? 'test' : held ? 'test' : 'train',
    };
  });
  for (const spec of specs) {
    for (const obs of spec.usable) {
      const group = groups.find(row => row.source === obs.source)!;
      obs.phase = group.phase;
      obs.coordinates = spec.coordinatesOf.get(obs.arc)!;
    }
    spec.observations.sort((a,b) => compareId(a.arc,b.arc));
    spec.usable.sort((a,b) => compareId(a.arc,b.arc));
  }
  settings.groups = groups;
  // A common coefficient is only announced when present-horizon, independent
  // evidence reaches enough stations and no one station dominates the weight.
  settings.shareable = names.map((name,i) => {
    const rows = specs.map(spec => {
      const docs = spec.usable.filter(obs => obs.phase === 'train' && obs.coordinates.includes(i));
      const independent = docs.filter(obs =>
        groups.find(group => group.source === obs.source)!.independent);
      return {station:spec.name,sources:independent.map(obs => obs.source),
        weight:sum(independent.map(obs => obs.weight))};
    }).filter(row => row.weight > 0);
    const total = sum(rows.map(row => row.weight));
    const concentrated = total > 0 ? Math.max(...rows.map(row => row.weight)) / total : 1;
    let reason = 'shared';
    // Weight cannot itself create a second station: the evidence must also
    // come from two independently recorded sources, not one restated pair.
    if (forcedLocal.includes(name)) reason = 'declared-local';
    else if (rows.length < settings.minimumStations ||
      sum(rows.map(row => row.sources.length)) < settings.minimumStations) {
      reason = 'single-station';
    } else if (concentrated > settings.dominance) reason = 'repeated-source';
    settings.reason[i] = reason;
    return reason === 'shared';
  });
  need(!settings.shareable.some(Boolean) || settings.localRidge > 0,
    '公共特征需要非零地方正则才能与地方偏移区分');
  const change = d.change === undefined ? null :
    record(d.change,['station','feature','delta'],['kind','probe'],'地方变化');
  settings.change = change ? {
    station:id(change.station,'变化场站'),
    feature:id(change.feature,'变化特征'),
    kind:oneOf(change.kind ?? 'local',['local','common'],'变化口径'),
    delta:quantity(change.delta,-20,20,'变化幅度'),
    probe:quantity(change.probe ?? 1e-4,1e-7,.05,'差分幅度'),
  } : null;
  const rules = readRules(d.solve ?? {});
  return {specs,settings,rules};
}

// MATH

function adjusted(spec: StationSpec, model: StationModel, s: number): Problem {
  return {...spec.problem,coefficients:spec.labels.map((_,k) =>
    model.common[spec.canonical[k]] + model.local[s][k])};
}

function penalty(model: StationModel, settings: Settings): number {
  let value = 0;
  for (const [i,coefficient] of model.common.entries()) {
    value += settings.ridge * (coefficient - settings.commonInitial[i]) ** 2 / 2;
  }
  for (const values of model.local) value += settings.localRidge * dot(values,values) / 2;
  return value;
}

function initial(settings: Settings): StationModel {
  return {common:settings.commonInitial.slice(),local:settings.localInitial.map(row => row.slice())};
}

function phaseOf(obs: StationObservation, side: 'train'|'test') {
  if (obs.phase === 'none') return false;
  return side === 'train' ? obs.phase === 'train' : obs.phase === 'test';
}

function evaluate(specs: StationSpec[], model: StationModel, side: 'train'|'test',
  rules: SolveRules, linear: LinearRules, withGradient: boolean): Evaluation {
  const points: Point[] = [];
  let error = 0;
  let complete = true;
  let cause: string | null = null;
  for (const [s,spec] of specs.entries()) {
    const selected = spec.usable.filter(obs => phaseOf(obs,side));
    const setup = prepare(adjusted(spec,model,s));
    const stub: Point = {state:'budget',kernel:null,output:null,observations:selected,
      gradient:null};
    if (setup.state === 'infeasible') {
      points.push({...stub,state:'infeasible'});
      if (selected.length) {complete = false; cause ??= 'infeasible:' + spec.name;}
      continue;
    }
    const output = balance(setup.kernel,rules);
    if (output.status !== 'converged' || !output.values) {
      points.push({...stub,state:output.status === 'numeric' ? 'numeric' : 'budget'});
      if (selected.length) {complete = false; cause ??= output.status + ':' + spec.name;}
      continue;
    }
    const offsets = new Map(spec.problem.arcs.map((edge,i) => [edge.id,i]));
    const active = new Set(setup.kernel.support.active.map(edge => edge.original));
    const usable = selected.filter(obs => active.has(offsets.get(obs.arc)!) || obs.value === 0);
    const normal = sum(usable.map(obs => obs.weight));
    const seed = new Array<number>(spec.problem.arcs.length).fill(0);
    let gradient: number[] | null = null;
    if (usable.length) {
      let stationError = 0;
      for (const obs of usable) {
        const offset = offsets.get(obs.arc)!;
        const residual = output.values[offset] - obs.value;
        stationError += obs.weight * residual ** 2 / (2 * normal);
        seed[offset] += obs.weight * residual / normal;
      }
      error += stationError;
      if (withGradient) {
        const adjoint = featureAdjoint(setup.kernel,output,seed,linear);
        if (adjoint.status !== 'checked' || !adjoint.features) {
          complete = false;
          cause ??= 'gradient:' + spec.name;
        } else gradient = adjoint.features;
      }
    }
    points.push({state:'ok',kernel:setup.kernel,output,observations:usable,gradient});
  }
  return {points,error,complete,cause};
}

function derivative(specs: StationSpec[], model: StationModel, evaluation: Evaluation,
  settings: Settings): {common:number[];local:number[][]} | null {
  const common = new Array<number>(settings.features.length).fill(0);
  const local = specs.map(row => new Array<number>(row.labels.length).fill(0));
  for (const [s,spec] of specs.entries()) {
    const point = evaluation.points[s];
    if (!point.observations.length) continue;
    if (!point.gradient) return null;
    for (const [k,value] of point.gradient.entries()) {
      const coordinate = spec.canonical[k];
      if (settings.shareable[coordinate]) {
        // Common and local terms on one observation would otherwise receive
        // the same gradient; half each keeps the update balanced and leaves
        // the residual to split the difference between the two terms.
        local[s][k] = value / 2;
        common[coordinate] += value / 2;
      } else {
        local[s][k] = value;
      }
    }
  }
  for (const [s,values] of local.entries()) {
    for (const [k,value] of values.entries()) {
      values[k] = value + settings.localRidge * model.local[s][k];
    }
  }
  for (const [i,value] of model.common.entries()) {
    common[i] += settings.ridge * (value - settings.commonInitial[i]);
  }
  return {common,local};
}

function movement(from: StationModel, to: StationModel) {
  return {
    common:to.common.map((value,i) => value - from.common[i]),
    local:to.local.map((row,s) => row.map((value,k) => value - from.local[s][k])),
  };
}

function overlap(gradient: {common:number[];local:number[][]},
  change: {common:number[];local:number[][]}) {
  let value = dot(gradient.common,change.common);
  for (const [s,row] of change.local.entries()) value += dot(gradient.local[s],row);
  return value;
}

function largest(change: {common:number[];local:number[][]}) {
  return maximum([...change.common,...change.local.flat()]);
}

function zero(change: {common:number[];local:number[][]}) {
  return change.common.every(v => v === 0) && change.local.every(row => row.every(v => v === 0));
}

function project(model: StationModel, command: {common:number[];local:number[][]},
  step: number, settings: Settings): StationModel {
  const common = model.common.map((value,i) => Math.max(settings.low[i],
    Math.min(settings.high[i],value - step * command.common[i])));
  const local = model.local.map((row,s) => row.map((value,k) => Math.max(-settings.localBound,
    Math.min(settings.localBound,value - step * command.local[s][k]))));
  return {common,local};
}

interface State {rounds:number;model:StationModel}

function fingerprint(specs: StationSpec[], settings: Settings, rules: SolveRules) {
  const stations = specs.map(spec => ({
    name:spec.name, problem:digest(spec.problem), labels:spec.labels, canonical:spec.canonical,
    observations:spec.usable.map(obs => ({arc:obs.arc,value:obs.value,weight:obs.weight,
      source:obs.source,future:obs.future,phase:obs.phase})),
    excluded:spec.excluded,
  }));
  // Round and evaluation counters only schedule work; continuing with a
  // larger budget must yield the same iteration as one longer run.
  const {rounds, evaluations, ...fixed} = settings;
  return digest({stations,settings:canonical(fixed),rules});
}

function restore(raw: unknown, specs: StationSpec[], settings: Settings,
  rules: SolveRules): State {
  if (raw === undefined) return {rounds:0,model:initial(settings)};
  const row = record(raw,stateKeys,[],'拟合检查点');
  const {digest:stamp,...body} = row;
  need(digest(body) === hashField(stamp,'检查点'),'拟合检查点内容已改变');
  need(row.fingerprint === hashField(fingerprint(specs,settings,rules),'拟合前件'),
    '拟合前件已改变');
  const common = vector(row.common,settings.features.length,-100,100,'检查点公共系数');
  const local = list(row.local,specs.length,specs.length,'检查点地方偏移',(values,i) =>
    vector(values,specs[i].labels.length,-100,100,'地方偏移[' + i + ']'));
  need(common.every((v,i) => settings.low[i] <= v && v <= settings.high[i]),
    '检查点公共系数超出许可范围');
  need(local.every(row0 => row0.every(v => Math.abs(v) <= settings.localBound)),
    '检查点地方偏移超出许可范围');
  return {rounds:integer(row.rounds,0,Number.MAX_SAFE_INTEGER,'已办轮数'),model:{common,local}};
}


function search(specs: StationSpec[], settings: Settings, rules: SolveRules, state: State,
  limit: number) {
  const history: {round:number;loss:number;observation:number;step:number}[] = [];
  let evaluations = 1;
  let status = 'budget';
  let projected: number | null = null;
  let point = evaluate(specs,state.model,'train',rules,settings.linear,true);
  const first = point.complete ? point.error + penalty(state.model,settings) : null;
  let loss: number | null = first;
  let cause: string | null = point.cause;
  if (first === null) return {status:'balance-unavailable',point,loss,first,evaluations,history,
    projected,cause};
  while (status === 'budget' && state.rounds < limit && evaluations < settings.evaluations) {
    const gradient = derivative(specs,state.model,point,settings);
    if (!gradient) {status = 'gradient-unavailable'; break;}
    const unit = movement(state.model,project(state.model,gradient,1,settings));
    projected = largest(unit);
    if (projected <= settings.tolerance) {status = 'stationary'; break;}
    let trial = settings.step;
    let accepted = false;
    while (evaluations < settings.evaluations) {
      const candidate = project(state.model,gradient,trial,settings);
      const change = movement(state.model,candidate);
      if (zero(change)) break;
      const check = evaluate(specs,candidate,'train',rules,settings.linear,false);
      evaluations++;
      if (check.complete) {
        const value = check.error + penalty(candidate,settings);
        if (value <= loss! + 1e-4 * overlap(gradient,change) && value < loss!) {
          state.model = candidate;
          state.rounds++;
          loss = value;
          history.push({round:state.rounds,loss:value,observation:check.error,step:trial});
          const stepped = evaluate(specs,candidate,'train',rules,settings.linear,true);
          evaluations++;
          point = stepped;
          accepted = true;
          break;
        }
      }
      trial *= .5;
      if (trial < 1e-10) break;
    }
    if (!accepted) {
      status = evaluations >= settings.evaluations ? 'budget' : 'step-rejected';
      break;
    }
  }
  return {status,point,loss,first,evaluations,history,projected,cause};
}

function stationLoss(spec: StationSpec, model: StationModel, s: number, options: {
  rules: SolveRules; phase: 'train'|'test';}): number | null {
  const selected = spec.usable.filter(obs => options.phase === 'train' ?
    obs.phase === 'train' : obs.phase === 'test');
  if (!selected.length) return null;
  const setup = prepare(adjusted(spec,model,s));
  if (setup.state === 'infeasible') return null;
  const output = balance(setup.kernel,options.rules);
  if (output.status !== 'converged' || !output.values) return null;
  const offsets = new Map(spec.problem.arcs.map((edge,i) => [edge.id,i]));
  const normal = sum(selected.map(obs => obs.weight));
  let value = 0;
  for (const obs of selected) {
    const residual = output.values[offsets.get(obs.arc)!] - obs.value;
    value += obs.weight * residual ** 2 / (2 * normal);
  }
  return value;
}

function described(model: StationModel, specs: StationSpec[], settings: Settings,
  rules: SolveRules) {
  return {
    common:settings.features.map((name,i) => ({
      feature:name,value:model.common[i],shareable:settings.shareable[i],reason:settings.reason[i],
    })),
    local:specs.map((spec,s) => ({
      station:spec.name,
      terms:spec.labels.map((label,k) => ({
        label,coordinate:spec.canonical[k],offset:model.local[s][k],
      })),
    })),
    allocations:specs.map((spec,s) => {
      const fitted = spec.usable.some(obs => obs.phase === 'train');
      const result = allocation(spec,model,s,rules,fitted);
      return {
        station:spec.name,input:digest(spec.problem),state:result.state,
        mass:result.mass,residual:result.residual,
        excluded:spec.excluded,
        observations:spec.usable.map(obs => ({
          arc:obs.arc,source:obs.source,value:obs.value,phase:obs.phase,
        })),
        reused:!fitted,
      };
    }),
  };
}

function allocation(spec: StationSpec, model: StationModel, s: number, rules: SolveRules,
  fitted: boolean) {
  // A station with no usable paired observation keeps its own recorded cost
  // terms. Only stations that actually contributed observations take the
  // fitted common and local model; no station borrows another station's mass.
  const setup = prepare(fitted ? adjusted(spec,model,s) : spec.problem);
  if (setup.state === 'infeasible') {
    return {state:'infeasible',mass:null,residual:null};
  }
  const output = balance(setup.kernel,rules);
  return {state:output.status,mass:output.margins?.total??null,
    residual:output.margins?.relative??null};
}

function holdout(specs: StationSpec[], settings: Settings, model: StationModel,
  rules: SolveRules) {
  const sourceGroup = (source: string) =>
    settings.groups.find(group => group.source === source)!;
  // Independently recorded, already-known sources are the only ones scored.
  // A source that repeats the same shipment at two stations is reported but
  // never summed into either side of the comparison.
  const score = (source: StationModel) => {
    const rows = specs.map((spec,s) => ({
      station:spec.name,
      observations:spec.usable.filter(obs => obs.phase === 'test').length,
      independent:spec.usable.filter(obs => obs.phase === 'test' &&
        sourceGroup(obs.source).independent).length,
      error:stationLoss(spec,source,s,{rules,phase:'test'}),
      loss:stationLoss(spec,source,s,{rules,phase:'train'}),
    }));
    const measured = rows.filter(row => row.observations > 0 && row.error !== null &&
      row.independent > 0);
    return {rows,total:measured.length ? sum(measured.map(row => row.error!)) : null,
      measured:measured.map(row => row.station)};
  };
  const after = score(model);
  const before = score(initial(settings));
  const unseen = specs.filter(spec => !spec.usable.some(obs => obs.phase === 'train'));
  const quoted = unseen.filter(spec => spec.usable.some(obs => obs.phase === 'test' &&
    sourceGroup(obs.source).independent));
  const improved = before.total !== null && after.total !== null &&
    before.total - after.total > settings.evidenceTolerance;
  const groups = settings.groups;
  return {
    state:quoted.length ? 'cross-station' : unseen.length ? 'no-evidence' : 'within-station',
    sources:{
      trained:groups.filter(group => group.phase === 'train').map(group => group.source),
      held:groups.filter(group => group.phase === 'test' && group.future === false)
        .map(group => group.source),
      future:groups.filter(group => group.future && !group.quarantine).map(group => group.source),
      quarantined:groups.filter(group => group.quarantine !== null)
        .map(group => ({source:group.source,reason:group.quarantine,stations:group.stations})),
      duplicated:groups.filter(group => !group.independent).map(group => ({
        source:group.source,stations:group.stations,
        role:group.phase === 'train' ? 'fit-only' : 'withheld',
      })),
    },
    stations:after.rows,
    unseenStations:unseen.map(spec => spec.name),
    quotedStations:quoted.map(spec => spec.name),
    initialError:before.total,
    finalError:after.total,
    improved:improved && quoted.length > 0,
    measurable:after.measured,
  };
}

function influence(specs: StationSpec[], settings: Settings, model: StationModel,
  rules: SolveRules) {
  const change = settings.change;
  if (!change) return null;
  const target = specs.find(spec => spec.name === change.station);
  need(target,'变化场站未登记');
  const coordinate = settings.features.indexOf(change.feature);
  need(coordinate >= 0,'变化特征未登记');
  const at = target.canonical.indexOf(coordinate);
  need(at >= 0,'变化特征不在该场站口径内');
  const added = change.kind === 'common' ? {
    common:model.common.map((value,i) => i === coordinate ? value + change.delta : value),
  } : {
    local:model.local.map((row,s) => row.map((value,k) =>
      s === specs.indexOf(target) && k === at ? value + change.delta : value)),
  };
  const moved: StationModel = {common:added.common ?? model.common,local:added.local ?? model.local};
  const rows = specs.map((spec,s) => {
    const base = stationLoss(spec,model,s,{rules,phase:'train'});
    const shifted = stationLoss(spec,moved,s,{rules,phase:'train'});
    return {
      station:spec.name,
      fitted:spec.usable.some(obs => obs.phase === 'train'),
      observations:spec.usable.filter(obs => obs.phase === 'train').length,
      loss:base,
      shifted,
      difference:base !== null && shifted !== null ? shifted - base : null,
    };
  });
  // A local change must move only the station that owns that local term. A
  // common change is declared to move every station, so it cannot be cited
  // as evidence for a single station's local habit.
  const leakage = rows.filter(row => row.station !== target.name && row.fitted &&
    row.difference !== null && Math.abs(row.difference) > settings.evidenceTolerance);
  const own = rows.find(row => row.station === target.name)!;
  return {
    station:target.name,feature:change.feature,kind:change.kind,delta:change.delta,
    moved:change.kind === 'common' ? 'all-stations' : 'own-station-only',
    own,
    stations:rows,
    leakage:leakage.map(row => row.station),
    isolated:leakage.length === 0,
    qualifies:change.kind === 'local' && rows.filter(row => row.fitted).length >= 2 &&
      leakage.length === 0 && own.difference !== null &&
      Math.abs(own.difference) > settings.evidenceTolerance,
    note:change.kind === 'local' ?
      '地方变化只允许改变本场站自己的项；其他场站移动即说明口径被错误共享' :
      '公共变化按声明改变所有场站，不能用来证明单站地方口径',
  };
}

export function crossStationFit(raw: unknown, checkpoint?: unknown, rules?: SolveRules) {
  const parsed = parse(raw);
  if (rules) parsed.rules = rules;
  const {specs,settings} = parsed;
  const state = restore(checkpoint,specs,settings,parsed.rules);
  const trainable = settings.groups.some(group => group.phase === 'train');
  const run = trainable ? search(specs,settings,parsed.rules,state,settings.rounds) :
    {status:'no-fit-material',point:null,loss:null,first:null,evaluations:0,history:[],projected:null,
      cause:'no present-horizon source'};
  const report = trainable ? holdout(specs,settings,state.model,parsed.rules) : {
    state:'no-fit-material',
    sources:{trained:[],held:[],future:[],quarantined:[],duplicated:[]},
    stations:[],unseenStations:specs.map(spec => spec.name),quotedStations:[],
    initialError:null,finalError:null,improved:false,measurable:[],
  };
  const fingerprintValue = fingerprint(specs,settings,parsed.rules);
  const snapshot = {fingerprint:fingerprintValue,rounds:state.rounds,
    common:state.model.common.slice(),local:state.model.local.map(row => row.slice())};
  const table = described(state.model,specs,settings,parsed.rules);
  return {
    status:run.status,
    ...table,
    start:run.first,
    loss:run.loss,
    observationLoss:run.point ? run.point.error : null,
    evaluations:run.evaluations,
    history:run.history,
    projected:run.projected,
    cause:run.cause,
    evidence:report,
    influence:influence(specs,settings,state.model,parsed.rules),
    checkpoint:{...snapshot,digest:digest(snapshot)},
    fingerprint:fingerprintValue,
  };
}
